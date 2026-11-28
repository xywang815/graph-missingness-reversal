"""Paired circular five-calendar-day bootstrap. Arrays: seed,date,model,confusion cell."""
from shared import *
def counts(y,pred,day,days,mask=None):
    keep=y>=0
    if mask is not None:keep&=mask
    return np.bincount(4*day[keep]+2*y[keep]+pred[keep],minlength=4*days).reshape(days,4)

def intervals(months,nboot=4000):
    ns=months[0].shape[0];rng=np.random.default_rng(261126)
    seeds=rng.integers(ns,size=(nboot,ns));indices=np.arange(nboot)[:,None]
    means=[];rep=[]
    for a in months:
        nd=a.shape[1];starts=rng.integers(nd,size=(nboot,(nd+4)//5))
        dates=((starts[:,:,None]+np.arange(5))%nd).reshape(nboot,-1)[:,:nd]
        frequencies=np.zeros((nboot,nd),int);np.add.at(frequencies,(indices,dates),1)
        cm=np.tensordot(frequencies,a,axes=([1],[1]))
        vals=c.f1cm(cm);vals[(cm.sum(-1)==0)]=np.nan
        rep.append(vals[indices,seeds].mean(1));means.append(c.f1cm(a.sum(1)).mean(0))
    return np.mean(means,0),np.mean(rep,0)
