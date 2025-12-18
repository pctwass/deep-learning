import sys

def progress_bar(progress, total, length=40):
    percent = 100 * (progress / total)
    filled = int(length * progress // total)
    bar = '█' * filled + '-' * (length - filled)
    sys.stdout.write(f'\r|{bar}| {percent:6.2f}%')
    sys.stdout.flush()