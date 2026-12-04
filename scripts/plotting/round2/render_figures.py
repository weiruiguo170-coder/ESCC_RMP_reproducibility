"""Replay the nine changed/new figures from the adjacent Source_Data directory."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from patches import figure1,figure6,figure9,figure_s8,figure_s9,figure_s10,figure_s11
from new_supplement import figure_s14,figure_s15

ROOT = Path(__file__).resolve().parents[3] / 'results/figures'
FIGURES = {'Fig1':figure1,'Fig6':figure6,'Fig9':figure9,'FigS8':figure_s8,'FigS9':figure_s9,
           'FigS10':figure_s10,'FigS11':figure_s11,'FigS14':figure_s14,'FigS15':figure_s15}

def export(fig,name,out):
    folder=out/('Supplementary_Figures' if name.startswith('FigS') else 'Main_Figures')
    folder.mkdir(exist_ok=True,parents=True)
    fig.canvas.draw()
    for ext,metadata in (('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None}),('png',None)):
        fig.savefig(folder/f'{name}.{ext}',dpi=600,facecolor='white',metadata=metadata)
    png=folder/f'{name}.png'
    with Image.open(png) as im:
        rgb=im.convert('RGB')
    rgb.save(png,dpi=(600,600))
    rgb.save(folder/f'{name}.tiff',dpi=(600,600),compression='tiff_lzw')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figures',nargs='*',metavar='FIGURE')
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    for name in args.figures or FIGURES:
        if name not in FIGURES:
            parser.error(f'Unknown figure {name}')
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            export(FIGURES[name](),name,args.output)
        print(f'Rendered {name}',flush=True)

