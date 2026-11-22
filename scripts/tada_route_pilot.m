function tada_route_pilot(tada_dir, output_dir, route)
  % Run the distributed task dynamics and CASY with a minimal Octave adapter.
  assert(any(strcmp(route, {"AB", "BA", "AH", "BH", "HH"})));
  if ~exist(output_dir, "dir"), mkdir(output_dir); end
  cd(output_dir);
  addpath(tada_dir);
  addpath(fullfile(tada_dir, "casy"), "-begin");
  addpath(pwd, "-begin");
  set(0, "defaultfigurevisible", "off");

  adapt_octave(tada_dir, "task_dynamics", "[a adot], options, adotdot", "[a; adot], options, adotdot");
  adapt_octave(tada_dir, "t_casy", "if mod(i, 10/1000) == 0", "if abs(i * 100 - round(i * 100)) < 1e-8");
  rehash();
  clear -f task_dynamics t_casy;

  a_at = action_frame(route, 'A');
  b_at = action_frame(route, 'B');
  name = ["pilot" lower(route)];
  f = fopen(["TV" name ".G"], "w");
  fprintf(f, "10 100 0 0\n");
  gesture(f, "VEL", "velum", 0, 100, -0.1, "NA=1");
  gesture(f, "LA", "lips0", 0, a_at, 8, "JA=8,UH=5,LH=1");
  gesture(f, "LP", "pro0", 0, a_at, 8, "LX=1");
  gesture(f, "TBCL", "body0", 0, b_at, 95, "JA=10,CL=1,CA=1");
  gesture(f, "TBCD", "degree0", 0, b_at, 5, "JA=1,CL=1,CA=1");
  gesture(f, "LA", "lips1", a_at, 100, 5, "JA=8,UH=5,LH=1");
  gesture(f, "LP", "pro1", a_at, 100, 12, "LX=1");
  gesture(f, "TBCL", "body1", b_at, 100, 125, "JA=10,CL=1,CA=1");
  gesture(f, "TBCD", "degree1", b_at, 100, 4, "JA=1,CL=1,CA=1");
  fclose(f);

  [score, weights, frame_ms, last] = make_gest(name);
  score = make_prom(score, frame_ms, last);
  [score, weights] = make_tvscore(score, weights, frame_ms, last);
  [x, rate, ~, ~, tract, ~, ~, ~, ~, ~, ~, ~, ~, ~, ~, formants] = ...
    t_casy(name, score, weights, frame_ms, last, 0, []);
  fprintf("%s: %d samples at %d Hz; %d tract frames; %d formant frames\n", ...
          route, length(x), rate, columns(tract), columns(formants));
  dlmwrite([route "_tract.csv"], tract', ",");
  dlmwrite([route "_formants.csv"], formants', ",");
  if isempty(x) || max(abs(x)) == 0
    error("CASY returned no voiced waveform for %s", route);
  end
  % Preserve unscaled samples for applying a common gain across routes.
  dlmwrite([route "_signal.csv"], x(:), "precision", "%.14g");
end

function adapt_octave(tada_dir, stem, before, after)
  filename = [stem ".m"];
  code = fileread(fullfile(tada_dir, filename));
  assert(~isempty(strfind(code, before)), "Unexpected TADA source version");
  code = strrep(code, before, after);
  code = regexprep(code, "h = waitbar\\([^\\n]*", "h = figure('visible','off');");
  code = regexprep(code, "(?m)^\\s*waitbar\\([^\\n]*", "");
  f = fopen(filename, "w");
  fprintf(f, "%s", code);
  fclose(f);
end

function frame = action_frame(route, action)
  frames = [22 52];
  k = find(route == action, 1);
  if isempty(k), frame = 100; else frame = frames(k); end
end

function gesture(file, name, id, start, stop, target, weights)
  if start < stop
    fprintf(file, "'%s' '%s' 0 %d %d 0 %g 8 1 %s 1 1\n", ...
            name, id, start, stop, target, weights);
  end
end
