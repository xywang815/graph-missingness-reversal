from common import *
from baselines import archived
from replay import comparisons
import copy

class Tower(nn.Module):
    def __init__(self,d):
        super().__init__();self.one=nn.Linear(d,128);self.two=nn.Linear(128,2)
        for lin in (self.one,self.two):
            nn.init.xavier_uniform_(lin.weight);nn.init.zeros_(lin.bias)
    def forward(self,t):
        x,p=t
        hidden=F.dropout(F.relu(self.one(x)),.5,self.training)
        out=F.linear(hidden,self.two.weight)
        return (out if p is None else p@out)+self.two.bias

def joint(v,mode,seed):
    torch.manual_seed(seed)
    nets=nn.ModuleList([Tower(12),Tower(12)])
    opt=torch.optim.Adam(nets.parameters(),lr=.01)
    features={k:(tensorview(q,'content'),tensorview(q,mode)) for k,q in v.items()}
    def forward(k):return sum(net(t) for net,t in zip(nets,features[k]))
    y=torch.as_tensor(v['train']['y']);best=-1
    for epoch in range(500):
        nets.train();opt.zero_grad();F.cross_entropy(forward('train'),y).backward();opt.step();nets.eval()
        with torch.no_grad():val=score(v['val']['y'],forward('val').numpy())
        if val>best+1e-8:best,chosen,state=val,epoch,copy.deepcopy(nets.state_dict())
        elif epoch-chosen>=50:break
    nets.load_state_dict(state)
    with torch.no_grad():return {k:forward(k).numpy() for k in features}

def main():
    directory=OUT/'operator_fits';directory.mkdir(exist_ok=True)
    for i in range(5):
        seed=i+500;dest=directory/f'{seed}.csv'
        if dest.exists():continue
        v=archived('Bay',i);scored={};base=load(ARCH/f'o0_s{seed}__fp__content'/'logits.npz')
        raw=v['train']['a'][:325,:325]
        for name,g in [('local',None),*comparisons(raw,seed)]:
            if name=='transpose':continue
            mod={k:dict(q,a=sp.block_diag([g]*(len(q['x'])//325),format='csr')) for k,q in v.items()} if g is not None else v
            scored['frozen',name]=fit(mod,'local' if g is None else 'native',seed+40000,base)
        for name in ('local','native'):
            scored['joint',name]=joint(v,name,seed+40000)
        rows=[(seed,rule,name,k,score(v[k]['y'],pred[k])) for (rule,name),pred in scored.items() for k in v if '_' in k]
        pd.DataFrame(rows,columns=['seed','fit','graph','view','f1']).to_csv(dest,index=False);print(seed,flush=True)
if __name__=='__main__':main()
