"""Progress bars (tqdm if installed, plain counters otherwise) and logging to file."""
import sys

try:
    from tqdm.auto import tqdm as bar
except ImportError:                                            # minimal stand-in
    class bar:
        def __init__(self, it=None, total=None, desc="", leave=True, **kw):
            self.it, self.desc, self.n = it, desc, 0
            self.total = total if total is not None else (len(it) if hasattr(it, "__len__") else None)

        def __iter__(self):
            for x in self.it:
                yield x
                self.update()

        def update(self, k=1):
            self.n += k
            print(f"\r{self.desc} {self.n}/{self.total}", end="", file=sys.stderr)

        def set_postfix_str(self, s):
            print(f"\r{self.desc} {self.n}/{self.total} {s}", end="", file=sys.stderr)

        def close(self):
            print(file=sys.stderr)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    bar.write = staticmethod(print)


class Log:
    """print() to the console (through tqdm, so bars are not broken) and to a log file."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        bar.write(msg)
        self.f.write(msg + "\n"); self.f.flush()
