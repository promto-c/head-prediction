"""Compile the fixed official GLR Edge ONNX graph into WebGPU-only static assets."""
import argparse,json,math,hashlib
from pathlib import Path
from collections import Counter
import onnx
from onnx import numpy_helper,helper,shape_inference

def num(s):return math.prod(s)
def strides(s):return [num(s[i+1:]) for i in range(len(s))]
def index(s,o,i='i'):
    pad=(1,)*(len(o)-len(s))+s
    # Broadcast dimension one always indexes zero.
    terms=[f'(({i}/{st}u)%{d}u)*{a}u' for d,e,st,a in zip(o,pad,strides(o),strides(pad)) if e!=1]
    return '+'.join(terms) or '0u'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--tile',type=int,choices=[16,32],default=16);a=ap.parse_args()
    model=shape_inference.infer_shapes(onnx.load(a.source));g=model.graph
    s={v.name:tuple(i.dim_value for i in v.type.tensor_type.shape.dim) for v in list(g.input)+list(g.value_info)+list(g.output)}
    constants={v.name:numpy_helper.to_array(v) for v in g.initializer};s.update({k:v.shape for k,v in constants.items()})
    aliases={};steps=[];weights={};data=bytearray()
    def alias(x):
        while x in aliases:x=aliases[x]
        return x
    def register(x):
        x=alias(x)
        if x in constants and x not in weights:
            raw=constants[x].astype('<f4').tobytes();weights[x]=[len(data),len(raw)];data.extend(raw)
        return x
    def opstep(name,ins,out,body,groups,wg=128):
        ins=[register(x) for x in ins]
        code=''.join(f'@group(0) @binding({i}) var<storage,read> x{i}:array<f32>;\n' for i,x in enumerate(ins))
        code+=f'@group(0) @binding({len(ins)}) var<storage,read_write> y:array<f32>;\n'+body
        steps.append(dict(name=name,inputs=ins,output=out,bytes=num(s[out])*4,shader=code,groups=groups))
    def flat(name,ins,out,expr):
        n=num(s[out]);groups=math.ceil(n/128);gx=min(groups,65535);gy=math.ceil(groups/gx)
        opstep(name,ins,out,f'@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u){{let i=id.x+id.y*{gx*128}u;if(i<{n}u){{y[i]={expr};}}}}',[gx,gy,1])
    unary={'Relu':lambda x:f'max({x},0.0)','Tanh':lambda x:f'tanh({x})','Sqrt':lambda x:f'sqrt({x})','Reciprocal':lambda x:f'(1.0/{x})','Exp':lambda x:f'exp({x})','Sign':lambda x:f'sign({x})','Abs':lambda x:f'abs({x})','Not':lambda x:f'(1.0-{x})'}
    binary={'Add':'+','Sub':'-','Mul':'*','Div':'/'}
    point=set(unary)|set(binary)|{'Min','LessOrEqual'}
    nodes=list(g.node);use=Counter(x for n in nodes for x in n.input);done=set()
    for ni,n in enumerate(nodes):
        if ni in done:continue
        op=n.op_type;ins=list(n.input);out=n.output[0];o=s[out];attrs={v.name:helper.get_attribute_value(v) for v in n.attribute}
        if op in ['Reshape','Cast']:
            aliases[out]=alias(ins[0]);continue
        if op in point:
            # Fuse adjacent exclusive same-shape pointwise nodes; avoid excessive bindings.
            used=[];exprs={}
            def expr(x):
                if x in exprs:return exprs[x]
                # preserve logical shape through aliases
                key=(alias(x),s[x])
                if key not in used:used.append(key)
                return f'x{used.index(key)}[{index(s[x],o)}]'
            def formula(nn):
                q=[expr(x) for x in nn.input];t=nn.op_type
                if t in unary:return unary[t](q[0])
                if t in binary:return f'({q[0]}{binary[t]}{q[1]})'
                if t=='Min':return f'min({q[0]},{q[1]})'
                return f'select(0.0,1.0,{q[0]}<={q[1]})'
            val=formula(n);last=out
            for j in range(ni+1,min(ni+12,len(nodes))):
                q=nodes[j]
                if q.op_type not in point or use[last]!=1 or last not in q.input or s[q.output[0]]!=o:break
                if len(used)+len(q.input)-1>6:break
                exprs[last]=val;val=formula(q);last=q.output[0];done.add(j)
            flat(op,[k[0] for k in used],last,val);continue
        if op=='Transpose':
            perm=attrs['perm'];expr='+'.join(f'((i/{st}u)%{d}u)*{strides(s[ins[0]])[p]}u' for st,d,p in zip(strides(o),o,perm) if d!=1) or '0u'
            flat(op,ins,out,f'x0[{expr}]');continue
        if op=='Concat':
            axis=attrs['axis'];inner=num(o[axis+1:]);assert len(ins)==2
            left=s[ins[0]][axis]*inner;right=s[ins[1]][axis]*inner;block=left+right
            flat(op,ins,out,f'select(x1[(i/{block}u)*{right}u+min(i%{block}u-{left}u,{right-1}u)],x0[(i/{block}u)*{left}u+min(i%{block}u,{left-1}u)],i%{block}u<{left}u)');continue
        if op=='ReduceMean':
            x=s[ins[0]];axis=int(constants[ins[1]][0]);assert axis==len(x)-1
            k=x[-1];opstep(op,ins[:1],out,f'''var<workgroup> v:array<f32,64>; @compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){{var sum=0.0;for(var j=l;j<{k}u;j+=64u){{sum+=x0[g.x*{k}u+j];}}v[l]=sum;workgroupBarrier();for(var d=32u;d>0u;d/=2u){{if(l<d){{v[l]+=v[l+d];}}workgroupBarrier();}}if(l==0u){{y[g.x]=v[0]/{k}.0;}}}}''',[num(o),1,1]);continue
        if op=='Softmax':
            k=o[-1];r=num(o)//k
            opstep(op,ins,out,f'''var<workgroup> v:array<f32,64>;var<workgroup> peak:f32;@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){{let b=g.x*{k}u;var m=-3.4e38;for(var j=l;j<{k}u;j+=64u){{m=max(m,x0[b+j]);}}v[l]=m;workgroupBarrier();for(var d=32u;d>0u;d/=2u){{if(l<d){{v[l]=max(v[l],v[l+d]);}}workgroupBarrier();}}if(l==0u){{peak=v[0];}}workgroupBarrier();var z=0.0;for(var j=l;j<{k}u;j+=64u){{z+=exp(x0[b+j]-peak);}}v[l]=z;workgroupBarrier();for(var d=32u;d>0u;d/=2u){{if(l<d){{v[l]+=v[l+d];}}workgroupBarrier();}}for(var j=l;j<{k}u;j+=64u){{y[b+j]=exp(x0[b+j]-peak)/v[0];}}}}''',[r,1,1]);continue
        if op=='MatMul':
            x,w=map(s.get,ins);m,k=x[-2:];k2,nc=w[-2:];assert k==k2
            batch=num(o[:-2]);ab=num(x[:-2]);bb=num(w[:-2]);assert ab in (1,batch) and bb in (1,batch)
            opstep(op,ins,out,gemm(m,nc,k,batch,ab,bb,False,tile=a.tile),[math.ceil(nc/a.tile),math.ceil(m/a.tile),batch]);continue
        if op=='Conv':
            x,w=map(s.get,ins[:2]);_,ic,h,wi=x;oc,ig,kh,kw=w;_,_,oh,ow=o
            sy,sx=attrs.get('strides',[1,1]);py,px,*_=attrs.get('pads',[0]*4);group=attrs.get('group',1);assert attrs.get('dilations',[1,1])==[1,1]
            # fuse the immediately following single-consumer ReLU.
            relu=ni+1<len(nodes) and nodes[ni+1].op_type=='Relu' and nodes[ni+1].input[0]==out and use[out]==1
            if relu:out=nodes[ni+1].output[0];done.add(ni+1)
            if kh==kw==1 and sy==sx==1 and group==1:
                opstep(op,ins,out,gemm(oc,oh*ow,ic,1,1,1,True,relu,a.tile),[math.ceil(oh*ow/a.tile),math.ceil(oc/a.tile),1]);continue
            expr='max(sum,0.0)' if relu else 'sum'
            b=f'''@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u){{let i=id.x+id.y*{min(math.ceil(num(o)/128),65535)*128}u;if(i>={num(o)}u){{return;}}let c=i/{oh*ow}u;let r=i/{ow}u%{oh}u;let col=i%{ow}u;var sum=x2[c];for(var k=0u;k<{ig}u;k++){{let ch=c/{oc//group}u*{ig}u+k;for(var a=0u;a<{kh}u;a++){{for(var b=0u;b<{kw}u;b++){{let yy=i32(r*{sy}u+a)-{py};let xx=i32(col*{sx}u+b)-{px};if(yy>=0&&yy<{h}&&xx>=0&&xx<{wi}){{sum+=x0[(ch*{h}u+u32(yy))*{wi}u+u32(xx)]*x1[((c*{ig}u+k)*{kh}u+a)*{kw}u+b];}}}}}}}}y[i]={expr};}}'''
            groups=math.ceil(num(o)/128);gx=min(groups,65535);opstep(op,ins,out,b,[gx,math.ceil(groups/gx),1]);continue
        raise ValueError(op)
    outputs=[alias(x.name) for x in g.output]
    # pack only required FP32 constants, no graph interpreter at runtime
    a.output.mkdir(parents=True,exist_ok=True)
    # tf2onnx's constant-folded labels vary between equivalent conversions.
    # The release receipt maps emitted constants in physical byte order back
    # to the qualified labels; the complete resulting plan is hash-pinned.
    receipt=json.loads(Path(__file__).with_name('edge_release.json').read_text())
    digest=hashlib.sha256(data).hexdigest()
    if digest!=receipt['weights_sha256'] or len(weights)!=len(receipt['weights']):
        raise ValueError('GLR Edge source does not match the qualified weights')
    rename=dict(zip(weights,receipt['weights']))
    canonical={rename[key]:value for key,value in weights.items()}
    for step in steps:
        step['inputs']=[rename.get(key,key) for key in step['inputs']]
    plan=json.dumps(dict(sourceSha256=receipt['source_onnx_sha256'],weightsSha256=digest,
                         weights=canonical,steps=steps,outputs=outputs))
    if hashlib.sha256(plan.encode()).hexdigest()!=receipt['plan_sha256']:
        raise ValueError('GLR Edge graph differs from the qualified execution plan')
    (a.output/'weights.bin').write_bytes(data)
    (a.output/'plan.json').write_text(plan)
    print('steps',len(steps),'weights',len(data))

def gemm(m,n,k,batch,ab,bb,conv,relu=False,tile=16):
    # 16x16 output tiles, 8x8 threads (four accumulators each)
    # Conv 1x1: A=OI weights, B=NCHW activations; bias by output row.
    a='x1' if conv else 'x0';b='x0' if conv else 'x1';bias='x2[r]' if conv else '0.0';ep='max(sum[z*2u+j]+BIAS,0.0)' if relu else 'sum[z*2u+j]+BIAS'
    rpt=tile//8;size=tile*16;ep=ep.replace('z*2u',f'z*{rpt}u')
    return f'''var<workgroup> A:array<f32,{size}>;var<workgroup> B:array<f32,{size}>;
@compute @workgroup_size(8,8) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){{
let tid=l.y*8u+l.x;var sum:array<f32,{rpt*rpt}>;
for(var base=0u;base<{k}u;base+=16u){{
 for(var i=tid;i<{size}u;i+=64u){{let r=g.y*{tile}u+i/16u;let c=g.x*{tile}u+i%{tile}u;let ka=base+i%16u;let kb=base+i/{tile}u;A[i]=0.0;B[i]=0.0;if(r<{m}u&&ka<{k}u){{A[i]={a}[(g.z%{ab}u*{m}u+r)*{k}u+ka];}}if(c<{n}u&&kb<{k}u){{B[i]={b}[(g.z%{bb}u*{k}u+kb)*{n}u+c];}}}}
 workgroupBarrier();for(var t=0u;t<16u;t++){{for(var z=0u;z<{rpt}u;z++){{let av=A[(l.y+z*8u)*16u+t];for(var j=0u;j<{rpt}u;j++){{sum[z*{rpt}u+j]+=av*B[t*{tile}u+l.x+j*8u];}}}}}}workgroupBarrier();
}}
for(var z=0u;z<{rpt}u;z++){{for(var j=0u;j<{rpt}u;j++){{let r=g.y*{tile}u+l.y+z*8u;let c=g.x*{tile}u+l.x+j*8u;if(r<{m}u&&c<{n}u){{y[(g.z*{m}u+r)*{n}u+c]={ep.replace('BIAS',bias)};}}}}}}
}}'''
if __name__=='__main__':main()
