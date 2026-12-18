"""Run pinned upstream hash bodies on synthetic image identifiers and tokens."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import sys
from replay_sm80_scheduler import source


def main(root):
    src = source(root,"core/kv_cache_utils.py","9dc9865541369d7c34a8d24ad541e1cb734f0f38")
    names = {"_gen_mm_extra_hash_keys","_gen_lora_extra_hash_keys",
             "_gen_prompt_embeds_extra_hash_keys","generate_block_hash_extra_keys","hash_block_tokens"}
    env = dict(BlockHash=bytes, NONE_HASH=bytes(32))
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in names:
            exec("from __future__ import annotations\n"+ast.unparse(fn),env)
    def chain(width, features, salt=None):
        req = NS(mm_features=[NS(identifier=name,mm_position=NS(offset=pos,length=n))
                              for pos,n,name in features],prompt_embeds=None,
                 cache_salt=salt,lora_request=None)
        result, index, parent = [], 0, None
        for start in range(0,6*width,width):
            extra,index = env["generate_block_hash_extra_keys"](req,start,start+width,index)
            mm = [item for item in extra or () if item[0]=="mm"]
            expected = [("mm",name,pos-start) for pos,n,name in features
                        if start < pos+n and pos < start+width]
            if mm != expected:
                raise AssertionError((features,start,mm,expected))
            parent = env["hash_block_tokens"](lambda obj:hashlib.sha256(repr(obj).encode()).digest(),
                                              parent,[7]*width,extra)
            result.append(parent)
        return result
    total = 0
    for width in (16,64,640):
        for pos in (0,1,width-1,width,width+1,2*width-1):
            for n in (1,width-1,width,width+1):
                for gap in (0,1,width):
                    second = pos+n+gap
                    features = [(pos,n,"red"),(second,width,"blue")]
                    ref = chain(width,features)
                    if ref != chain(width,features) or ref[0] == chain(width,features,"salt")[0]:
                        raise AssertionError("repeat or salt")
                    for i in (0,1):
                        changed = features.copy()
                        x,y,_ = changed[i]
                        changed[i] = (x,y,"green")
                        actual = chain(width,changed)
                        if any((a==b) != (j < x//width) for j,(a,b) in enumerate(zip(ref,actual))):
                            raise AssertionError((features,i))
                        total += 1
    print(total,"image substitutions passed pinned block hash replay")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
