"""Create a macOS LaunchAgent; user explicitly loads it after freezing. No broker."""
import argparse,plistlib,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if not (root/'data/paper_2027/manifest.json').is_file(): raise SystemExit('freeze paper specification first')
    logs=root/'data/paper_logs';logs.mkdir(parents=True,exist_ok=True)
    d={'Label':'com.alpha-research.paper2027','ProgramArguments':[sys.executable,str(root/'scripts/run_forward_paper.py'),'daily'],'WorkingDirectory':str(root),'StartInterval':900,'RunAtLoad':True,'StandardOutPath':str(logs/'stdout.log'),'StandardErrorPath':str(logs/'stderr.log')}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('wb') as f: plistlib.dump(d,f)
    print('Created',a.out,'; load manually using launchctl bootstrap gui/$(id -u) PATH')
if __name__=='__main__':main()
