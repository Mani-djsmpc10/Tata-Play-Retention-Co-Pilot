"""Run the complete four-part Tata Play capstone pipeline in dependency order."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT))
from scripts.part_a import run as part_a
from scripts.part_b import run as part_b
from scripts.part_c import run as part_c
from scripts.part_d import run as part_d
from scripts.llm_demos import run as llm_demos

def main():
    """Execute Parts A-D and refresh the README report from measured outputs."""
    results={'part_a':part_a(),'part_b':part_b(),'part_c':part_c(),'part_d':part_d(),'llm_demos':llm_demos()}
    (ROOT/'outputs/run_summary.json').write_text(json.dumps(results,indent=2,default=str))
    print('Completed Parts A-D. See outputs/ and README.md.')
if __name__=='__main__': main()
