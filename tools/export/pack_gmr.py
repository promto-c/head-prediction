"""Pack the official camera-conditioned GMR Large TFLite for native WebGPU.

Use the original external tensor buffers; no ONNX graph execution or retraining.
The exact graph layout is asserted before producing sharded K×N GPU weights.
"""
import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema



def pack(source: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        model = schema.Model.GetRootAsModel(raw, 0)
        sig = next(model.SignatureDefs(i) for i in range(model.SignatureDefsLength())
                   if model.SignatureDefs(i).SignatureKey() == b'inference_with_camera_to_image')
        graph = model.Subgraphs(sig.SubgraphIndex())
        assert graph.OperatorsLength() == 2025
        op_names = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}

        def op(index, name):
            node = graph.Operators(index)
            actual = op_names[model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()]
            assert actual == name, (index, actual, name)
            return node

        def shape(index):
            t = graph.Tensors(index)
            return tuple(t.ShapeAsNumpy()) if t.ShapeLength() else ()

        def array(index):
            t = graph.Tensors(index)
            assert t.Type() == schema.TensorType.FLOAT32
            b = model.Buffers(t.Buffer())
            if b.Offset() and b.Size():
                assert b.Offset() + b.Size() <= len(raw)
                data = np.frombuffer(raw, dtype='<f4', count=b.Size()//4, offset=b.Offset()).copy()
            else:
                data = np.frombuffer(b.DataAsNumpy(), dtype='<f4').copy()
            assert data.size == np.prod(shape(index), dtype=np.int64)
            return data.reshape(shape(index))

        def const(index, name):
            return name, array(index), False

        def linear(index, name, bias=True, force_fp32=False):
            node = op(index, 'FULLY_CONNECTED')
            weight = array(node.Inputs(1))
            assert weight.ndim == 2
            result = [(name, weight.T, not force_fp32 and weight.size >= 65536)]
            if bias:
                assert node.InputsLength() == 3 and node.Inputs(2) >= 0
                b = array(node.Inputs(2))
                assert b.size == weight.shape[0]
                result.append((name + 'Bias', b, False))
            else:
                assert node.InputsLength() == 2 or node.Inputs(2) == -1
            return result

        def norm(start, name, width=1024):
            assert op(start, 'MUL').Inputs(0) == op(start, 'MUL').Inputs(1)
            gamma = array(op(start+10, 'MUL').Inputs(1))
            beta = array(op(start+12, 'ADD').Inputs(1))
            assert gamma.size == beta.size == width
            return [(name + 'Gamma', gamma.reshape(-1), False), (name + 'Beta', beta.reshape(-1), False)]

        def shard(file, items):
            entries = {}
            with (output / (file + '.tmp')).open('wb') as writer:
                for key, values, half in items:
                    assert key not in entries
                    values = np.asarray(values)
                    assert np.isfinite(values).all()
                    if half:
                        assert np.abs(values).max() <= 65504
                    data = np.ascontiguousarray(values, dtype='<f2' if half else '<f4')
                    entries[key] = dict(offset=writer.tell(), bytes=data.nbytes,
                                        shape=list(data.shape), format='fp16' if half else 'fp32')
                    writer.write(data.tobytes())
                    if writer.tell() % 4:
                        writer.write(b'\x00' * (4-writer.tell()%4))
            temp = output / (file + '.tmp')
            size = temp.stat().st_size
            with temp.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            temp.replace(output / file)
            return dict(file=file, bytes=size, sha256=digest, weights=entries)

        conv=op(9,'CONV_2D')
        conv_options=schema.Conv2DOptions()
        conv_options.Init(conv.BuiltinOptions().Bytes,conv.BuiltinOptions().Pos)
        assert conv_options.StrideH()==conv_options.StrideW()==14
        assert conv_options.DilationHFactor()==conv_options.DilationWFactor()==1
        assert conv_options.Padding()==schema.Padding.VALID
        assert conv_options.FusedActivationFunction()==schema.ActivationFunctionType.NONE
        assert op(8,'CAST').Inputs(0)==0 and op(8,'CAST').Outputs(0)==conv.Inputs(0)
        patch = array(conv.Inputs(1))
        assert patch.shape == (1024,14,14,3)
        assert shape(op(12, 'CONCATENATION').Outputs(0)) == (1,326,1024)
        position = array(op(10, 'ADD').Inputs(1))
        # Same half storage as the qualified ONNX conversion for this large constant.
        emb = shard('embedding.bin', [
            ('patch', patch.reshape(1024,588).T, True),
            const(op(9,'CONV_2D').Inputs(2), 'patchBias'),
            ('position',position.astype('<f2').astype('<f4').reshape(324,1024),False),
            const(op(12,'CONCATENATION').Inputs(0),'prefix'),
        ])

        encoder=[]
        for i in range(24):
            start=13+46*i
            assert shape(op(start,'MUL').Inputs(0))==(1,326,1024)
            assert op(start+45, 'ADD').OutputsLength()==1
            items=norm(start,'norm1') + norm(start+29,'norm2')
            for offset,name in [(13,'k'),(15,'v'),(17,'q'),(27,'projection'),(42,'up'),(44,'down')]:
                items += linear(start+offset,name)
            encoder.append(shard(f'encoder-{i:02d}.bin',items))

        # Camera token: 48 Fourier features -> 256 LayerNorm GELU -> 1024.
        # Initial decoder query norm is already constant-folded in TFLite.
        query = (array(op(1189,'MUL').Inputs(1)) /
                 np.sqrt((array(op(1185,'SUB').Inputs(0)) -
                          array(op(1185,'SUB').Inputs(1)) + array(op(1186,'ADD').Inputs(1)))[:,:,None])
                 * array(op(1190,'MUL').Inputs(1)) + array(op(1191,'ADD').Inputs(1)))
        camera = shard('camera.bin', norm(1117,'encoderNorm') +
                      linear(1167,'cameraUp',force_fp32=True) + norm(1168,'cameraNorm',256) +
                      linear(1182,'cameraDown',force_fp32=True) +
                      [('initialQuery',query,False), const(op(1220,'ADD').Inputs(1),'initialResidual'),
                       const(op(1158,'MUL').Inputs(1),'frequencies')])
        # Verify exact constants used in camera and post-process formulae.
        for idx,val in [(729,1e-6),(728,1e-6),(724,1e-6),(726,126),(727,252),
                        (714,1e-7),(715,1),(716,np.finfo(np.float32).eps),
                        (717,126),(718,.002)]:
            assert np.all(array(idx)==np.float32(val)),idx
        decoder=[]
        for i in range(10):
            cross=1205+78*i
            assert shape(op(cross, 'FULLY_CONNECTED').Inputs(0))==(1,327,1024)
            items=[]
            if i == 0:
                items += norm(1192,'contextNorm')
            else:
                self_start=1238+78*(i-1)
                items += norm(self_start,'selfNorm')
                for offset,name in [(13,'selfK'),(15,'selfV'),(17,'selfQ'),(27,'selfOut')]:
                    items += linear(self_start+offset,name)
                items += norm(self_start+29,'queryNorm')
                # TFLite reuses the same context mean, variance and normalized residual.
                items += [const(op(cross-3,'MUL').Inputs(1),'contextNormGamma'),
                          const(op(cross-1,'ADD').Inputs(1),'contextNormBeta')]
            for offset,name in [(0,'k'),(2,'v'),(4,'q'),(14,'out')]:
                items += linear(cross+offset,name,bias=not(i==0 and name=='out'))
            items += norm(cross+16,'mlpNorm') + linear(cross+29,'up') + linear(cross+31,'down')
            decoder.append(shard(f'decoder-{i:02d}.bin',items))
        heads=shard('heads.bin',norm(1940,'finalNorm')+
                    linear(1958,'rot',force_fp32=True)+linear(1960,'trans',force_fp32=True)+
                    linear(1961,'identity')+linear(1962,'expression'))
        # Read original output slices, rather than guessing order of the learned query tokens.
        def int_array(index):
            t=graph.Tensors(index); assert t.Type()==schema.TensorType.INT32
            b=model.Buffers(t.Buffer())
            return np.frombuffer(raw,dtype='<i4',count=b.Size()//4,offset=b.Offset()).copy() if b.Size() else np.frombuffer(b.DataAsNumpy(),dtype='<i4').copy()
        first=int(int_array(op(1953,'SLICE').Inputs(1))[1])
        token_rows=[first+int(int_array(op(i,'SLICE').Inputs(1))[1]) for i in range(1954,1958)]
        assert token_rows==[4,5,6,7]
        assert [int_array(op(i,'SLICE').Inputs(1)).tolist() for i in (1130,1132,1134,1136)]==[
            [0,0,0],[0,1,1],[0,0,2],[0,1,2]]
        pack_options=schema.PackOptions()
        pack_op=op(2005,'PACK')
        pack_options.Init(pack_op.BuiltinOptions().Bytes,pack_op.BuiltinOptions().Pos)
        assert pack_options.Axis()==-1 and pack_options.ValuesCount()==3
        manifest=dict(version=1,sourceSha256=hashlib.sha256(raw).hexdigest(),identity='gnm-v4-gmr-head-vit-large-camera',
                      embedding=emb,encoder=encoder,camera=camera,decoder=decoder,heads=heads,
                      headRows=token_rows,weightBytes=sum(x['bytes'] for x in [emb,*encoder,camera,*decoder,heads]))
        temp=output/'manifest.tmp'
        temp.write_text(json.dumps(manifest,indent=2)+'\n')
        temp.replace(output/'manifest.json')
        print('Packed',manifest['weightBytes'],'bytes',output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    pack(args.source,args.output)
