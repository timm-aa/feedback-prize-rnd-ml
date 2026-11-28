"""Package HW3 changes and aggregate results, preserving HW1 and HW2."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    root = Path(__file__).resolve().parents[1]
    paths = ['.gitignore','HW3.md','configs/hw3.json','docs/HW3_PLAN.md','docs/HW3_CASE_NOTES.json',
             'src/hw3_diagnostics.py','src/hw3_analyze.py','src/hw3_report.py',
             'tests/test_hw3.py','scripts/run_hw3.sh','scripts/package_hw3.py']
    paths += ['reports/hw3/'+name for name in ['config_resolved.json','data_audit.json','run_metadata.json',
              'verification.json','metrics.json','noise_audit.json','slices.csv','class_slices.csv',
              'candidate_confusion.csv','error_cases.json','error_categories.json','fold_metrics.csv',
              'events.jsonl','robustness.csv']]
    paths += [p.relative_to(root).as_posix() for p in sorted((root/'reports/hw3/figures').glob('*.png'))]
    for path in paths:
        if not (root/path).is_file():
            raise FileNotFoundError(path)
    target = root/'dist/hw3-update.zip'
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target,'w',ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(root/path,path)
    print(f'Saved {len(paths)} HW3 files to {target}')


if __name__ == '__main__':
    main()
