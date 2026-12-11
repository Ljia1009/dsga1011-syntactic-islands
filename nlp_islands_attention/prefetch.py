"""Run on an internet-enabled node before an offline compute job."""
import argparse
from huggingface_hub import snapshot_download
import nltk
from slor import MODELS

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-brown', action='store_true')
    args = p.parse_args()
    if not args.skip_brown and not nltk.download('brown', raise_on_error=True):
        raise RuntimeError('Brown download failed')
    for repo in MODELS.values():
        path = snapshot_download(repo_id=repo, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        print(repo,path,flush=True)
