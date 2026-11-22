import java.io.ByteArrayInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import jass.generators.Filter;
import jass.generators.GlottalWave;
import jass.generators.KellyLochbaumFilter;
import jass.generators.RightLoadedWebsterTube;
import jass.generators.TubeModel;

/** Offline driver for the Webster tube and Rosenberg source used by the ArtiSynth vocal-tract demo. */
class ArtisynthRoutePilot {
    private static final int RATE = 40000;
    private static final int BLOCK = 128;
    private static final int LIPS_START = 36;
    private static final String[] ROUTES = {"AB", "BA", "AH", "BH", "HH"};

    private static double[] readPreset(String line) {
        String[] fields = line.trim().split("\\s+");
        double[] area = new double[fields.length - 2];
        for (int i = 0; i < area.length; i++) {
            area[i] = Double.parseDouble(fields[i + 1]);
        }
        return area;
    }

    private static double progress(double time, double end) {
        return Math.min(1, Math.max(0, (time - end + 0.060) / 0.060));
    }

    private static RightLoadedWebsterTube webster(TubeModel tube) {
        TubeModel nasal = new TubeModel(3);
        nasal.setLength(.12);
        nasal.setRadius(0, .002);
        nasal.setRadius(1, .008);
        nasal.setRadius(2, .010);
        RightLoadedWebsterTube filter = new RightLoadedWebsterTube(RATE, tube, .15, nasal, .12, .5);
        filter.velumNasal = 0;
        filter.useLipModel = false;
        filter.setFlowNoiseLevel(0);
        filter.changeTubeModel();
        return filter;
    }

    private static void updateRadii(TubeModel tube, double[] from, double[] to, double a, double b) {
        for (int i = 0; i < from.length; i++) {
            double mix = i < LIPS_START ? b : a;
            double area = from[i] + mix * (to[i] - from[i]);
            tube.setRadius(i, Math.sqrt(area / Math.PI) / 100);
        }
    }

    private static void updateFilter(Filter filter, TubeModel tube, int sections) {
        if (filter instanceof RightLoadedWebsterTube webster) {
            webster.changeTubeModel();
        } else if (filter instanceof KellyLochbaumFilter kelly) {
            double[] radii = new double[sections];
            for (int i = 0; i < sections; i++) {
                radii[i] = tube.getRadius(i);
            }
            kelly.setAllCylinderRadii(radii);
        }
    }

    private static double[] render(String route, double[] from, double[] to, boolean useWebster) throws Exception {
        TubeModel tube = new TubeModel(from.length);
        tube.setLength(.174);
        updateRadii(tube, from, to, 0, 0);
        Filter filter = useWebster ? webster(tube) : new KellyLochbaumFilter(RATE, from.length);
        updateFilter(filter, tube, from.length);
        GlottalWave source = new GlottalWave(RATE, BLOCK);
        source.setFrequency(115);
        source.setVolume(useWebster ? 0.000002f : 0.3f);
        float[] block = new float[BLOCK];
        double[] out = new double[RATE];
        double previousA = 0;
        double previousB = 0;
        for (int start = 0; start < out.length; start += BLOCK) {
            double time = (start + BLOCK / 2.0) / RATE;
            double first = progress(time, .28);
            double second = progress(time, .58);
            double a = route.charAt(0) == 'A' ? first : route.charAt(1) == 'A' ? second : 0;
            double b = route.charAt(0) == 'B' ? first : route.charAt(1) == 'B' ? second : 0;
            if (a != previousA || b != previousB) {
                updateRadii(tube, from, to, a, b);
                updateFilter(filter, tube, from.length);
                previousA = a;
                previousB = b;
            }
            filter.filter(block, source.getBuffer(1 + start / BLOCK), BLOCK, 0);
            for (int i = 0; i < BLOCK && start + i < out.length; i++) {
                out[start + i] = block[i];
                if (!Double.isFinite(out[start + i])) {
                    throw new ArithmeticException("Nonfinite pressure in " + route);
                }
            }
        }
        return out;
    }

    private static void write(Path output, double[] out, double gain, Random noise) throws Exception {
        ByteBuffer pcm = ByteBuffer.allocate(2 * out.length).order(ByteOrder.LITTLE_ENDIAN);
        for (double value : out) {
            double dither = noise == null ? 0 : noise.nextGaussian() * 48;
            long sample = Math.round(gain * value + dither);
            if (sample < Short.MIN_VALUE || sample > Short.MAX_VALUE) {
                throw new ArithmeticException("PCM clipped in " + output);
            }
            pcm.putShort((short) sample);
        }
        AudioFormat format = new AudioFormat(RATE, 16, 1, true, false);
        try (var bytes = new ByteArrayInputStream(pcm.array());
             var stream = new AudioInputStream(bytes, format, out.length)) {
            AudioSystem.write(stream, AudioFileFormat.Type.WAVE, output.toFile());
        }
    }

    private static void panel(Path output, double[] from, double[] to,
                              int bases, long geometrySeed, String[] seeds) throws Exception {
        if (bases < 1 || seeds.length == 0) {
            throw new IllegalArgumentException("A panel requires geometries and noise seeds");
        }
        Random geometry = new Random(geometrySeed);
        try (var controls = Files.newBufferedWriter(output.resolve("areas.csv"))) {
            for (int basis = 0; basis < bases; basis++) {
                double[] variedFrom = from.clone();
                double[] variedTo = to.clone();
                for (int i = 0; i < from.length; i++) {
                    double variation = 1 + .025 * (2 * geometry.nextDouble() - 1);
                    variedFrom[i] *= variation;
                    variedTo[i] *= variation;
                }
                for (double[] pose : new double[][]{variedFrom, variedTo}) {
                    controls.write(Integer.toString(basis));
                    for (double area : pose) {
                        controls.write("," + area);
                    }
                    controls.newLine();
                }
                for (String route : ROUTES) {
                    double[] signal = render(route, variedFrom, variedTo, false);
                    for (String seed : seeds) {
                        var id = "jass-iu-%03d-%s-%s.wav".formatted(basis, seed, route);
                        write(output.resolve(id), signal, 14000, new Random(Long.parseLong(seed) + 7919L * basis));
                    }
                }
                if ((basis + 1) % 12 == 0) {
                    System.out.printf("Rendered %d geometries%n", basis + 1);
                }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 3 && args.length != 6) {
            throw new IllegalArgumentException("Usage: ArtisynthRoutePilot PRESETS OUTPUT webster|kelly [BASES SEED NOISE_CSV]");
        }
        boolean useWebster = args[2].equals("webster");
        var rows = Files.readAllLines(Path.of(args[0]));
        var from = readPreset(rows.get(2));
        var to = readPreset(rows.get(20));
        if (from.length != 40 || to.length != 40) {
            throw new IllegalArgumentException("Unexpected shape in the ArtiSynth area presets");
        }
        Path output = Files.createDirectories(Path.of(args[1]));
        if (args.length == 6) {
            if (useWebster) {
                throw new IllegalArgumentException("The panel is defined for the Kelly–Lochbaum component");
            }
            panel(output, from, to, Integer.parseInt(args[3]), Long.parseLong(args[4]), args[5].split(","));
            return;
        }
        double[][] waves = new double[ROUTES.length][];
        double peak = 0;
        for (int i = 0; i < ROUTES.length; i++) {
            waves[i] = render(ROUTES[i], from, to, useWebster);
            for (double sample : waves[i]) {
                peak = Math.max(Math.abs(sample), peak);
            }
        }
        if (peak <= 0) {
            throw new ArithmeticException("All routes are silent");
        }
        System.out.printf("Shared pre-gain peak %.8g%n", peak);
        for (int i = 0; i < ROUTES.length; i++) {
            write(output.resolve(ROUTES[i] + ".wav"), waves[i], 16000 / peak, null);
        }
    }
}
