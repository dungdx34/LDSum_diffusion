"""Local-file stand-in for blobfile (only what the project uses)."""
import glob as _glob
import os
import shutil

BlobFile = open
join = os.path.join
exists = os.path.exists
dirname = os.path.dirname
basename = os.path.basename
isdir = os.path.isdir
listdir = os.listdir
remove = os.remove
copy = shutil.copyfile
glob = _glob.glob


def makedirs(p):
    os.makedirs(p, exist_ok=True)
