"""Send the new lines of a LoggerNet data file (TOA5 .dat) to SolGuard. For a station SolGuard cannot reach directly
(the logger behind a 4G modem without an open web port): LoggerNet collects as it does now, this script forwards.

  python toa5_push.py "C:\\Campbellsci\\LoggerNet\\CR1000XSeries_RawData5Seconds.dat" https://<public address>/s/<station code>

Only Python 3 (no packages). It never touches the logger or LoggerNet: it reads the file LoggerNet writes.
  * Remembers how far it sent (<file>.solguard-offset next to the file), so a restart sends nothing twice.
  * A lost internet connection: it keeps the lines and sends them when the link is back (the engine also removes
    duplicates by record number and time).
  * LoggerNet started a new file (program changed, file rotated): it starts again from the new header.
Run it at start-up (Windows Task Scheduler: "At log on", repeat if it stops).
"""
import os
import sys
import time
import urllib.error
import urllib.request

EVERY_S = 30          # look for new lines this often
BATCH_LINES = 2000    # at most this many data lines per request (a long outage is sent in parts)


def header_and_size(path):
    with open(path, 'rb') as fh:
        head = b''.join(fh.readline() for _ in range(4))
        return head, os.path.getsize(path)


def send(url, body):
    req = urllib.request.Request(url, data=body, method='POST', headers={'Content-Type': 'text/csv; charset=utf-8'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode('utf-8', 'replace')


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    path, url = sys.argv[1], sys.argv[2]
    mark = path + '.solguard-offset'
    off = int(open(mark).read().strip() or 0) if os.path.exists(mark) else 0
    wait = EVERY_S
    while True:
        try:
            head, size = header_and_size(path)
            if not head.startswith(b'"TOA5"'):
                raise ValueError('not a TOA5 file (LoggerNet: Setup > Data Files > File Format = ASCII Table Data (TOA5))')
            if size < off:          # a new file: start after its header
                off = 0
            if off < len(head):
                off = len(head)
            if size > off:
                with open(path, 'rb') as fh:
                    fh.seek(off)
                    lines = []
                    while len(lines) < BATCH_LINES:
                        ln = fh.readline()
                        if not ln or not ln.endswith(b'\n'):   # a line LoggerNet is still writing: next time
                            break
                        lines.append(ln)
                if lines:
                    status, text = send(url, head + b''.join(lines))
                    if status >= 300:
                        raise RuntimeError(f'SolGuard answered {status}: {text[:200]}')
                    off += sum(len(x) for x in lines)
                    with open(mark, 'w') as m:
                        m.write(str(off))
                    print(time.strftime('%H:%M:%S'), f'sent {len(lines)} lines: {text[:120]}', flush=True)
                    if len(lines) == BATCH_LINES:
                        continue        # more waiting: send the next part at once
            wait = EVERY_S
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            print(time.strftime('%H:%M:%S'), f'not sent ({e}); trying again in {wait} s', flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 900)  # a long outage: try less often, up to every 15 min
            continue
        time.sleep(EVERY_S)


if __name__ == '__main__':
    main()
