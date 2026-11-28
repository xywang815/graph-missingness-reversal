"""Cross training and inference edges in the exact historical checkpoints."""
from common import *
raw=bayfiles();rows=[]
for seed in range(500,505):
    ctx=f'o0_s{seed}'
    for month in ('may','june'):
        _,y,a=raw[month];view=month+'_reverse'
        mask=load(BAY/'public'/ctx/(view+'.npz'))['missing'].astype('f')
        c=load(ARCH/f'{ctx}__fp__content'/'logits.npz')[view]
        local=load(ARCH/f'{ctx}__fp__branch_local'/'logits.npz')[view]
        for fitted in ('native','symmetric'):
            w=weights(ctx,'branch_'+fitted)
            for used,g in [('native',a),('symmetric',a.maximum(a.T))]:
                b=forward(mask,normalize(g),w);pred=c+b
                if fitted==used:
                    actual=load(ARCH/f'{ctx}__fp__branch_{fitted}'/'logits.npz')[view]
                    np.testing.assert_allclose(pred,actual,atol=1e-4,rtol=1e-4)
                margin=(2*y-1)*(b[:,1]-b[:,0]);good=c.argmax(1)==y;after=pred.argmax(1)==y
                rows.append((seed,month,fitted,used,100*(score(y,pred)-score(y,local)),margin.mean(),np.mean(good&~after),np.mean(~good&after)))
pd.DataFrame(rows,columns=['seed','month','fit','inference','delta','correct_class_margin','damaged','corrected']).to_csv(OUT/'margin_cross.csv',index=False)
