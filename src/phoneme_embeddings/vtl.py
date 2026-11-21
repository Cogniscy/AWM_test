"""Minimal official VocalTractLab 2.4 C API adapter (one instance per process).

The DLL and speaker models remain external; this module does not redistribute them.
"""
import ctypes as ct
import os
from pathlib import Path
import numpy as np


class VocalTractLab:
    def __init__(self,directory,speaker='JD2.speaker'):
        directory=Path(directory).resolve()
        self.handle=os.add_dll_directory(str(directory))
        self.dll=ct.CDLL(str(directory/'VocalTractLabApi.dll'))
        self.check(self.dll.vtlInitialize(ct.c_char_p(str(directory/speaker).encode('utf-8'))))
        values=[ct.c_int() for _ in range(4)]
        self.check(self.dll.vtlGetConstants(*(ct.byref(v) for v in values)))
        self.sr,self.tube_sections,self.tract_size,self.glottis_size=[v.value for v in values]
        self.T=ct.c_double*self.tract_size;self.G=ct.c_double*self.glottis_size
        names=ct.create_string_buffer(32*self.tract_size)
        self.minimum,self.maximum,self.neutral=self.T(),self.T(),self.T()
        self.check(self.dll.vtlGetTractParamInfo(names,self.minimum,self.maximum,self.neutral))
        self.names=names.value.decode().split()
        names=ct.create_string_buffer(32*self.glottis_size)
        low,high,self.glottis_neutral=self.G(),self.G(),self.G()
        self.check(self.dll.vtlGetGlottisParamInfo(names,low,high,self.glottis_neutral))
        self.glottis_names=names.value.decode().split()

    @staticmethod
    def check(code):
        if code!=0:raise RuntimeError('VocalTractLab API returned '+str(code))

    def shape(self,name):
        shape=self.T();self.check(self.dll.vtlGetTractParams(ct.c_char_p(name.encode()),shape))
        return np.array(shape)

    def tube(self,shape):
        lengths=(ct.c_double*self.tube_sections)();areas=(ct.c_double*self.tube_sections)()
        articulators=(ct.c_int*self.tube_sections)();incisor=ct.c_double();side=ct.c_double();velum=ct.c_double()
        self.check(self.dll.vtlTractToTube(self.T(*shape),lengths,areas,articulators,ct.byref(incisor),ct.byref(side),ct.byref(velum)))
        return {'lengths_cm':list(lengths),'areas_cm2':list(areas),'articulators':list(articulators),
                'incisor_cm':incisor.value,'tongue_side':side.value,'velum_cm2':velum.value}

    def resonance(self, shape, order, fft_size=4096):
        """Interpolate a numbered transfer-function maximum between 100 and 5000 Hz."""
        spectrum_type = ct.c_double * fft_size
        magnitude, phase = spectrum_type(), spectrum_type()
        self.check(self.dll.vtlGetTransferFunction(self.T(*shape), fft_size, magnitude, phase))
        db = 20 * np.log10(np.maximum(np.array(magnitude[:fft_size // 2]), 1e-9))
        frequency = np.arange(len(db)) * self.sr / fft_size
        peaks = np.flatnonzero((db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:])) + 1
        peaks = peaks[(frequency[peaks] > 100) & (frequency[peaks] < 5000)]
        if not 1 <= order <= len(peaks):
            raise ValueError("Requested VTL resonance unavailable in the registered band")
        i = peaks[order - 1]
        offset = 0.5 * (db[i - 1] - db[i + 1]) / (db[i - 1] - 2*db[i] + db[i + 1])
        value = float((i + offset) * self.sr / fft_size)
        if not np.isfinite(value) or abs(offset) > 0.500001:
            raise ValueError("Invalid parabolic interpolation of VTL resonance")
        return value

    def synthesize(self,shape,duration=.5,pressure=8000,c_seed=None):
        if c_seed is not None:
            # Experimental Windows runtime hook; validate for the exact DLL/runtime.
            # Not an officially exposed VocalTractLab API seed setter.
            runtime=ct.CDLL('ucrtbase.dll')
            runtime.srand.argtypes=[ct.c_uint];runtime.srand.restype=None
            runtime.srand(int(c_seed))
        self.check(self.dll.vtlResetTractSynthesis())
        q=self.T(*shape);g=self.G(*self.glottis_neutral);g[1]=0
        empty=(ct.c_double*1)();self.check(self.dll.vtlSynthesisAddTract(0,empty,q,g))
        ramp_count=int(.05*self.sr);steady_count=int(duration*self.sr)-ramp_count
        if steady_count<=0:raise ValueError('Synthesis duration too short')
        a=(ct.c_double*ramp_count)();b=(ct.c_double*steady_count)();g[1]=pressure
        self.check(self.dll.vtlSynthesisAddTract(ramp_count,a,q,g))
        self.check(self.dll.vtlSynthesisAddTract(steady_count,b,q,g))
        signal=np.concatenate([np.array(a),np.array(b)])
        if not np.isfinite(signal).all():raise ValueError('Nonfinite synthesis')
        return signal

    def close(self):
        self.dll.vtlClose();self.handle.close()
