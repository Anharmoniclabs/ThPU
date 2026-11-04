"""Read only the GGUF header, including from an incomplete first shard."""
import argparse
import json
import struct

FORMATS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def inspect(path,include_tensors=False):
    with open(path,'rb') as f:
        def number(fmt):
            return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():
            return f.read(number('Q')).decode('utf-8')
        def value(kind, keep=True):
            if kind==8: return string()
            if kind==9:
                subtype, count=number('I'), number('Q')
                if subtype in FORMATS:
                    f.seek(count*struct.calcsize('<'+FORMATS[subtype]),1)
                else:
                    for _ in range(count): value(subtype,False)
                return {'element_type':subtype,'count':count}
            return number(FORMATS[kind])
        if f.read(4)!=b'GGUF': raise ValueError('Not GGUF')
        version=number('I')
        if version!=3: raise ValueError('Expected GGUF v3')
        tensors, count=number('Q'),number('Q')
        meta={}
        for _ in range(count):
            key=string()
            meta[key]=value(number('I'))
        result={'version':version,'tensors_in_shard':tensors,'metadata':meta,'header_bytes':f.tell()}
        if include_tensors:
            result['tensors']=[]
            for _ in range(tensors):
                name=string(); dimensions=number('I')
                shape=[number('Q') for _ in range(dimensions)]
                kind=number('I'); offset=number('Q')
                result['tensors'].append({'name':name,'shape':shape,'type':kind,'offset':offset})
            alignment=meta.get('general.alignment',32)
            result['data_offset']=(f.tell()+alignment-1)//alignment*alignment
        return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file')
    args=parser.parse_args()
    print(json.dumps(inspect(args.file),indent=2))
