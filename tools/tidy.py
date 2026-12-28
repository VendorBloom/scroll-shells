"""Take files out of the branch "results", its history included: python tools/tidy.py PATTERN [PATTERN ...]"""
import subprocess, sys
def git(*a, **k):
    return subprocess.run(["git", *a], check=True, text=True, capture_output=True, **k).stdout
git("config", "user.name", "github-actions[bot]"); git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
git("fetch", "-q", "--depth", "1", "origin", "results"); git("worktree", "add", "-q", "--detach", "/tmp/tidy", "FETCH_HEAD")
print(git("rm", "-q", "-r", "--ignore-unmatch", *sys.argv[1:], cwd="/tmp/tidy") or "removed")
git("checkout", "-q", "--orphan", "fresh", cwd="/tmp/tidy"); git("commit", "-qm", "Results so far", cwd="/tmp/tidy")
git("push", "-q", "--force", "origin", "HEAD:results", cwd="/tmp/tidy")
print(len(git("ls-files", cwd="/tmp/tidy").splitlines()), "files kept")
