"""Launch ASR using the runtime selected by the dashboard host profile."""
import os
from pathlib import Path
import sys


def choose_python(legacy_python, environ):
    if environ.get('STREAMING_ASR_USE_BLACKWELL') != '1':
        return Path(legacy_python)
    override = environ.get('STREAMING_ASR_BLACKWELL_PYTHON')
    if override:
        return Path(override).expanduser()
    return Path(legacy_python).resolve().parents[2] / 'streaming_asr_blackwell' / 'bin' / 'python'


def main():
    interpreter = choose_python(sys.executable, os.environ)
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise SystemExit(
            'The selected ASR launch profile requires the isolated Blackwell runtime. '
            f'Missing interpreter: {interpreter}. Run bash setup_blackwell_environment.sh '
            'once, or set STREAMING_ASR_BLACKWELL_PYTHON to a compatible ASR interpreter.'
        )
    print(f'[ASR runtime] python={interpreter}; '
          f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)
    # exec preserves the launcher-owned PID and every GPU/network setting.
    os.execv(str(interpreter), [str(interpreter), *sys.argv[1:]])


if __name__ == '__main__':
    main()
