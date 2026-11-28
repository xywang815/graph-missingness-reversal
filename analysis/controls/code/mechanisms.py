from shared import *
from replay import mechanisms
from resample import counts
import json

def run(city):
    bay=city=='Bay';p5=ROOT/'experiments/metr_la/bundle'
    scales=json.loads((p5/'normalizations.json').read_text())
    if bay:complete=c.bayfiles()
    directory=OUT/'mechanisms';directory.mkdir(exist_ok=True)
    for seed in range(500,505) if bay else range(400,410):
        ctx=f'o0_s{seed}';runs=c.ARCH if bay else ROOT/'work/metr_la/results/runs'
        w={}
        for mode in ('content','branch_local','branch_native'):
            state=torch.load(runs/f'{ctx}__fp__{mode}/best.pt',map_location='cpu',weights_only=True)
            w[mode]=[state[f'convs.{j}.{field}'].numpy() for j in (0,1) for field in ('lin.weight','bias')]
        for month,split,days in [('may',3,31),('june',4,30)]:
            dest=directory/f'{city}-{seed}-{month}.npz'
            if dest.exists():continue
            if bay:
                x,y,a=complete[month];sc=json.loads((c.BAY/'public'/ctx/'scale.json').read_text())
                day=np.arange(len(y))//325;kwargs={};name=month+'_reverse'
                orig=c.load(c.BAY/'public'/ctx/(name+'.npz'))['missing']
            else:
                b=c.load(p5/f'data/complete/target_{month}.npz');sc=scales[ctx];co=scales['complete']
                x=b['x']*np.asarray(co['std'],'f')+np.asarray(co['mean'],'f')
                y=c.load(p5/f'private/target_{month}.npz')['y'];a=c.matrix(b['edge_index'],b['edge_weight'],len(y))
                day=np.array([int(t[-2:])-1 for t in b['day']])
                name='target_'+month+'_a4';orig=c.load(p5/f'data/{ctx}/{name}.npz')['missing']
                kwargs=dict(sensor_ids=b['sensor'],n_sensors=207,label_bit=orig[:,-1])
            z=(x-np.array(sc['mean'],'f'))/np.array(sc['std'],'f');p=c.normalize(a)
            def logits(mask):
                fill=c.fp(z,mask,a);base=c.forward(fill,p,w['content']);m=mask.astype('f')
                return [base,base+c.forward(m,None,w['branch_local']),base+c.forward(m,p,w['branch_native'])]
            for mode,calc in zip(w,logits(orig)):
                expected=c.load(runs/f'{ctx}__fp__{mode}/logits.npz')[name]
                np.testing.assert_allclose(calc,expected,atol=.0003,rtol=.0002)
            daily={};real={}
            for rate in (.1,.2,.3,.5,.7):
                for mech,mask in mechanisms(x,y,rate,seed,split,**kwargs):
                    key=f'{mech}_{rate:.1f}';vals=logits(mask)
                    daily[key]=np.stack([counts(y,zz.argmax(1),day,days) for zz in vals],1);real[key]=mask.mean()
            np.savez_compressed(dest,**daily,realized=np.array(list(real.values())));print(dest.name,flush=True)
if __name__=='__main__':run(sys.argv[1])
