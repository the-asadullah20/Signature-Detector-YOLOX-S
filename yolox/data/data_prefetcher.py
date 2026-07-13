import torch

class DataPrefetcher:
    def __init__(self, loader):
        self.loader = iter(loader)
        self._cuda_available = torch.cuda.is_available()
        if self._cuda_available:
            self.stream = torch.cuda.Stream()
            self.preload()
        else:
            # CPU Fallback: Skip stream initialization
            self.preload()
            
    def preload(self):
        try:
            # Load the next batch
            self.next_input, self.next_target, _, _ = next(self.loader)
        except StopIteration:
            self.next_input = None
            self.next_target = None
            return
            
        if self._cuda_available:
            with torch.cuda.stream(self.stream):
                self.next_input = self.next_input.cuda(non_blocking=True)
                self.next_target = self.next_target.cuda(non_blocking=True)
                
    def next(self):
        input = self.next_input
        target = self.next_target
        if self._cuda_available and input is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        self.preload()
        return input, target
