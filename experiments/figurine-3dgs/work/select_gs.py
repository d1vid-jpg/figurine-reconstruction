from pathlib import Path
import ast,shutil,statistics
root=Path('work')
def score(p):
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('Held-out foreground PSNR:'):
            return statistics.mean(ast.literal_eval(line.split(':',1)[1].strip()))
    raise RuntimeError('training did not finish')
initial=score(root/'train_gs.log')
refined=score(root/'refine_gs.log')
print('held-out PSNR averages:',initial,refined,flush=True)
if initial>refined:
    shutil.copyfile(root/'gs/initial.pt',root/'gs/trained.pt')
