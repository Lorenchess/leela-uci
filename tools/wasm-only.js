// test wrapper: pretend this browser has no WebGPU, then load the real worker
Object.defineProperty(self.navigator, 'gpu', { value: undefined, configurable: true });
importScripts('leela-worker.js');
