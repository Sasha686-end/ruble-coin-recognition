"""Сравнение фиксированных весов на отложенной домашней серии и каталоговой val."""
import csv
from collections import Counter
import torch
from PIL import Image
from .model import ROOT
from .phone_predict import phone_predictor


def main():
    torch.set_num_threads(2)
    out=ROOT/'results/course/user_phone'
    with (ROOT/'phone_data/manifest.csv').open() as f:
        photos=[ROOT/r['file'] for r in csv.DictReader(f) if r['split']=='holdout']
    groups={'phone_holdout':photos,'catalogue_val':sorted((ROOT/'data/val').glob('*/*.jpg'))}
    with (out/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['version','group','file','truth','prediction','score','clear'])
        for version,path in [('previous',ROOT/'results/course/phone/model.pt'),('adapted',out/'candidate.pt')]:
            predict=phone_predictor(path)
            for group,paths in groups.items():
                counts=Counter()
                for path in paths:
                    with Image.open(path) as im: scores,_,_,clear=predict(im)
                    name,score=scores[0]
                    counts['correct']+=int(name==path.parent.name)
                    counts['confident_correct']+=int(clear and name==path.parent.name)
                    writer.writerow([version,group,path.relative_to(ROOT),path.parent.name,name,score,clear])
                print(version,group,len(paths),counts,flush=True)


if __name__=='__main__':
    main()
