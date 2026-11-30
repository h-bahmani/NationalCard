"""Private child entrypoint: retain only recognizers between independent requests."""
import contextlib
import json
from pathlib import Path
import sys
import time


def serve():
    import cv2

    cv2.setNumThreads(1)
    readers = None
    for line in sys.stdin:
        request = json.loads(line)
        start = time.monotonic()
        reused = readers is not None
        try:
            # Libraries can log to stdout. Keep that out of the response protocol.
            with contextlib.redirect_stdout(sys.stderr):
                from local_worker import run
                if readers is None:
                    from persian_reader import PersianReader
                    readers = (PersianReader(), None, [], [])
                def progress(payload):
                    sys.__stdout__.write(json.dumps({'token': request['token'], 'progress': payload}) + '\n')
                    sys.__stdout__.flush()
                if request.get('warmup'):
                    if readers[3]:
                        raise RuntimeError('Optional OCR engines failed to load')
                    fields = {}
                else:
                    fields = run(request['source'], readers=readers, progress=progress)
            result = {'ok': True, 'fields': fields, 'elapsed_seconds': round(time.monotonic() - start, 3), 'models_reused': reused}
        except Exception as exc:
            result = {'ok': False, 'error': type(exc).__name__, 'message': str(exc)[:700]}
            readers = None
        Path(request['output']).write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        print(request['token'], flush=True)


if __name__ == '__main__':
    serve()
