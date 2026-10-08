"""Read-only NVML whole-device VRAM sampling (includes desktop usage)."""
import ctypes
import threading


class Memory(ctypes.Structure):
    _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]


class VRAMMonitor:
    def __init__(self, index=0):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle=ctypes.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index),ctypes.byref(self.handle)))
        self.peak=0;self.samples=0;self.error=None
        self.stop_event=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def check(self,code):
        if code:raise RuntimeError(f'NVML error {code}')
    def sample(self):
        m=Memory();self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(m)))
        self.peak=max(self.peak,int(m.used));self.samples+=1
    def run(self):
        try:
            while not self.stop_event.wait(.02):self.sample()
        except Exception as exc:self.error=exc
    def start(self):
        self.sample();self.thread.start();return self
    def stop(self):
        self.stop_event.set();self.thread.join();self.sample()
        self.check(self.lib.nvmlShutdown())
        if self.error:raise self.error
        return {'peak_device_used_bytes':self.peak,'samples':self.samples,'sample_period_ms':20,
                'scope':'Whole GPU including desktop and CUDA context; sampled peak is a lower bound'}
