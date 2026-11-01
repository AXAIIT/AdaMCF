"""独立冻结七个官方 train 划分中的剪枝、α 和内部验证样本；不使用 Alpaca。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from transformers import AutoTokenizer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from phi2_data import HARNESS_REVISION, build_task, file_sha256, load_protocol, training_pair

def encode_pair(context,continuation,tokenizer,max_length):
    encoded=tokenizer(context+continuation,add_special_tokens=False,return_offsets_mapping=True,
                      truncation=False,padding=False,return_attention_mask=False)
    ids=list(encoded['input_ids'])
    labels=[token if end>len(context) else -100 for token,(start,end) in zip(ids,encoded['offset_mapping'])]
    if not any(label!=-100 for label in labels):raise ValueError('正确续写没有监督 token。')
    ids.append(tokenizer.eos_token_id);labels.append(tokenizer.eos_token_id)
    if len(ids)>max_length:return None
    return ids,labels


def prepare(args):
    if args.output.exists():raise FileExistsError('数据输出目录已存在，拒绝覆盖。')
    quotas={'train':args.train_per_task,'alpha':args.alpha_per_task,'eval':args.eval_per_task}
    if min(quotas.values())<1 or args.max_length<8:raise ValueError('配额必须为正，长度至少为 8。')
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:raise ValueError('需要 fast tokenizer 和 EOS。')
    tasks=load_protocol(args.protocol)
    eval_fingerprints=set();evaluation_sources={}
    for name,info in tasks.items():
        task,path,hashes=build_task(name,info)
        for doc in task.eval_docs:
            eval_fingerprints.add(training_pair(task,doc)[3])
        evaluation_sources[name]={'path':str(path),'sha256':file_sha256(path),'rows':len(task.eval_docs),'task_definition_sha256':hashes}
        del task
    rows={split:[] for split in quotas};selected_fingerprints=set();sources={};rejected=Counter()
    for index,(name,info) in enumerate(tasks.items()):
        task,path,hashes=build_task(name,info,'training');docs=task.eval_docs
        order=list(range(len(docs)));random.Random(args.seed+index).shuffle(order)
        needed=sum(quotas.values());selected=[]
        for source_row in order:
            doc=docs[source_row]
            try:context,answer,gold,fingerprint=training_pair(task,doc)
            except (ValueError,TypeError,IndexError):rejected[name+':invalid_label']+=1;continue
            if fingerprint in eval_fingerprints:rejected[name+':official_eval_overlap']+=1;continue
            if fingerprint in selected_fingerprints:rejected[name+':duplicate']+=1;continue
            encoded=encode_pair(context,answer,tokenizer,args.max_length)
            if encoded is None:rejected[name+':overlength']+=1;continue
            ids,labels=encoded
            selected.append({'row_id':f'{name}:train:{source_row}','task':name,'source_split':'train',
                             'source_row_id':source_row,'correct_choice':gold,'input_ids':ids,'labels':labels,
                             'question_sha256':fingerprint})
            selected_fingerprints.add(fingerprint)
            if len(selected)==needed:break
        if len(selected)<needed:raise ValueError(f'{name} 可用训练样本不足 {needed}，仅 {len(selected)}。')
        offset=0
        for split,count in quotas.items():rows[split].extend(selected[offset:offset+count]);offset+=count
        sources[name]={'path':str(path),'sha256':file_sha256(path),'official_split':'train',
                       'source_rows':len(docs),'selected_rows':needed,'task_definition_sha256':hashes}
        print(json.dumps({'task':name,'source_rows':len(docs),'selected':needed}),flush=True)
        del task,docs
    args.output.mkdir(parents=True)
    manifest={'format_version':1,'purpose':'seven_official_train_splits_user_recipe_v1','alpaca_used':False,
              'model_dir':str(args.model_dir),'seed':args.seed,'max_length':args.max_length,
              'loss_on':'correct_continuation_and_eos','pad_token_id':tokenizer.eos_token_id,
              'prompt_truncation':'none_filter_overlength_training_only','label_mask':'joint_encoding_offsets',
              'source':'seven_official_train_splits','source_files':sources,'evaluation_sources':evaluation_sources,
              'source_sha256':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),
              'harness_revision':HARNESS_REVISION,'preprocessor_sha256':file_sha256(__file__),
              'tokenizer_files':{p.name:file_sha256(p) for p in sorted(args.model_dir.iterdir()) if p.is_file() and p.suffix in ('.json','.txt')},
              'official_eval_question_overlap_removed':True,'rejected_candidates':dict(rejected),'splits':{}}
    for split,items in rows.items():
        random.Random(args.seed+100+list(quotas).index(split)).shuffle(items)
        path=args.output/(split+'.jsonl')
        with path.open('w',encoding='utf-8',newline='\n') as stream:
            for row in items:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        manifest['splits'][split]={'file':path.name,'rows':len(items),'row_ids':[r['row_id'] for r in items],
                                   'supervised_tokens':sum(sum(x!=-100 for x in r['labels'][1:]) for r in items),
                                   'task_counts':dict(Counter(r['task'] for r in items)),
                                   'max_actual_length':max(len(r['input_ids']) for r in items),'sha256':file_sha256(path)}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'prepare.log').write_text(json.dumps({'quotas_per_task':quotas,'rejected_candidates':dict(rejected),
        'sources':sources,'evaluation_sources':evaluation_sources},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(args.output),'counts':{k:len(v) for k,v in rows.items()},'alpaca_used':False}),flush=True)



_CORPUS_TOKENIZER=None
def _encode_corpus_batch(payload):
    global _CORPUS_TOKENIZER
    model_dir,rows=payload
    if _CORPUS_TOKENIZER is None:
        _CORPUS_TOKENIZER=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
        _CORPUS_TOKENIZER.model_max_length=10**30
    return [(key,ids+[_CORPUS_TOKENIZER.eos_token_id]) for (key,_),ids in
            zip(rows,_CORPUS_TOKENIZER([text for _,text in rows],add_special_tokens=False)['input_ids'])]


def prepare_corpus(args):
    """C4/Alpaca 新配方：只读取已经完成全源审计的独立角色。

    C4 训练参考 Transformers run_clm 的串接/定长切段；文档间添加真实 EOS。
    Alpaca 使用 Stanford 模板，联合编码并按 offsets 屏蔽提示，不截断回答。
    """
    import sqlite3
    import shutil
    import math
    root = args.corpus_root
    audit = json.loads((root/'source_audit.json').read_text(encoding='utf-8'))
    if audit['state'] != 'completed':raise ValueError('全源审计尚未完成。')
    if args.output.exists():raise FileExistsError('预处理输出已存在。')
    args.output.mkdir(parents=True)
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,use_fast=True)
    tokenizer.model_max_length=10**30
    model_config=json.loads((args.model_dir/'config.json').read_text())
    if not 2 <= args.max_length <= model_config['max_position_embeddings']:
        raise ValueError('长度超过模型上下文。')
    db=sqlite3.connect(f'file:{root / "dedup.sqlite"}?mode=ro',uri=True)
    stats={};splits={}
    def save(role,iterator):
        path=args.output/(role+'.jsonl');ids=[];tokens=0;longest=0
        with path.open('w',encoding='utf-8') as stream:
            for row in iterator:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');ids.append(row['row_id'])
                if len(ids)%4096==0:print(json.dumps({'role':role,'written_rows':len(ids)}),flush=True)
                tokens+=sum(t!=-100 for t in row['labels'][1:]);longest=max(longest,len(row['input_ids']))
        splits[role]={'file':'../'+path.name,'rows':len(ids),'row_ids':ids,'supervised_tokens':tokens,
            'max_actual_length':longest,'sha256':file_sha256(path)}
        print(json.dumps({'role':role,'rows':len(ids),'supervised_tokens':tokens}),flush=True)
    def c4_rows(role,limit=None):
        # alpha/eval 按稳定文档 SHA 取有限子集；长文随机窗口，短文保留全部。
        candidates=db.execute('select hash,path,line from docs where role=? order by hash', (role,))
        if limit is not None:candidates=list(candidates.fetchmany(limit))
        by_path={}
        for key,path,line in candidates:by_path.setdefault(path,{})[line]=key
        buffer=[];index=0;raw_tokens=0
        rng=random.Random(args.seed+sum(map(ord,role)))
        def document_batches():
            batch=[]
            for path,selected in sorted(by_path.items()):
                if file_sha256(path)!=audit['sources'][path]['sha256']:raise ValueError('原始源文件摘要变化。')
                with open(path,encoding='utf-8') as stream:
                    for line,text in enumerate(stream,1):
                        if line not in selected:continue
                        batch.append((selected[line],json.loads(text)['text']))
                        if len(batch)==128:yield (str(args.model_dir),batch);batch=[]
            if batch:yield (str(args.model_dir),batch)
        def encoded_batches():
            if getattr(args,'corpus_workers',1)==1:
                for payload in document_batches():yield _encode_corpus_batch(payload)
            else:
                from concurrent.futures import ProcessPoolExecutor
                from collections import deque
                queue=deque()
                with ProcessPoolExecutor(max_workers=args.corpus_workers) as executor:
                    for payload in document_batches():
                        queue.append(executor.submit(_encode_corpus_batch,payload))
                        if len(queue)>=args.corpus_workers*2:yield queue.popleft().result()
                    while queue:yield queue.popleft().result()
        for batch in encoded_batches():
            for key,ids in batch:
                raw_tokens+=len(ids)
                if limit is not None:
                    start=rng.randrange(max(1,len(ids)-args.max_length+1));chunk=ids[start:start+args.max_length]
                    if len(chunk)<2:continue
                    yield {'row_id':f'{role}:{key}','task':'c4','input_ids':chunk,'labels':chunk.copy(),'document_sha256':key}
                else:
                    buffer.extend(ids)
                    while len(buffer)>=args.max_length:
                        chunk=buffer[:args.max_length];del buffer[:args.max_length]
                        yield {'row_id':f'{role}:block:{index}','task':'c4','input_ids':chunk,'labels':chunk.copy()}
                        index+=1
        tail=len(buffer)
        # 不丢弃训练尾部；动态 padding 在 collate 内按长度构造 mask。
        if limit is None and tail>=2:
            yield {'row_id':f'{role}:block:{index}','task':'c4','input_ids':buffer,'labels':buffer.copy()}
        stats[role]={'tokenized_tokens':raw_tokens,'final_tail_tokens':tail,'documents':sum(map(len,by_path.values()))}
    for role,limit in [('validation',args.corpus_eval_samples),('alpha',args.corpus_alpha_samples),
                       ('pruning',None),('recovery',None)]:save(role,c4_rows(role,limit))
    import re
    import pyarrow.parquet as pq
    def words(text):return re.findall(r'\w+',text.casefold())
    protected=set()
    source_files=[Path(item['local_file']) for item in json.loads(args.protocol.read_text())['tasks']]
    source_files.append(Path('/adminGroup/datasets_source203/llm_pruning/wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet'))
    for path in source_files:
        for row in pq.read_table(path).to_pylist():
            for key in ('question','passage','goal','ctx','sentence','fact1','text'):
                if isinstance(row.get(key),str):
                    tokens=words(row[key]);protected.update(tuple(tokens[i:i+13]) for i in range(len(tokens)-12))
    alpaca=args.alpaca_source
    raw=json.loads(alpaca.read_text(encoding='utf-8'));seen=set();alpaca_rows={'alpaca_train':[],'alpaca_eval':[]}
    rejected=Counter()
    for i,row in enumerate(raw):
        if not row['output'].strip():rejected['empty_response']+=1;continue
        context=' '.join((row['instruction']+'\n'+row.get('input','')).casefold().split())
        complete=' '.join((context+'\n'+row['output']).casefold().split())
        digest=hashlib.sha256(complete.encode()).hexdigest()
        if digest in seen:rejected['duplicate']+=1;continue
        seen.add(digest)
        # 与所有 C4 角色进行精确规范化内容去重；语义近重复不作已解决声明。
        if db.execute('select 1 from docs where hash=?',(digest,)).fetchone():
            rejected['c4_overlap']+=1;continue
        tokens=words(row['instruction']+' '+row.get('input','')+' '+row['output'])
        if any(tuple(tokens[j:j+13]) in protected for j in range(len(tokens)-12)):
            rejected['potential_eval_overlap']+=1;continue
        preamble=('Below is an instruction that describes a task, paired with an input that provides further context. '
                  'Write a response that appropriately completes the request.\n\n') if row.get('input','').strip() else (
                  'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n')
        prompt=preamble+'### Instruction:\n'+row['instruction']+'\n\n'
        if row.get('input','').strip():prompt+='### Input:\n'+row['input']+'\n\n'
        prompt+='### Response:'
        encoded=tokenizer(prompt+row['output'],add_special_tokens=False,return_offsets_mapping=True)
        ids=encoded['input_ids']+[tokenizer.eos_token_id]
        if len(ids)>args.max_length:rejected['overlength_no_truncation']+=1;continue
        labels=[token if offset[0]>=len(prompt) else -100 for token,offset in zip(encoded['input_ids'],encoded['offset_mapping'])]+[tokenizer.eos_token_id]
        if sum(x!=-100 for x in labels[1:])<2:rejected['no_answer_tokens']+=1;continue
        group=hashlib.sha256(context.encode()).hexdigest()
        role='alpaca_eval' if int(group[:16],16)/16**16 < args.alpaca_eval_fraction else 'alpaca_train'
        alpaca_rows[role].append({'row_id':f'alpaca:{i}','task':'alpaca','input_ids':ids,'labels':labels,'instruction_group_sha256':group})
    for role,rows in alpaca_rows.items():save(role,rows)
    save('empty',[])
    shared={'format_version':1,'model_dir':str(args.model_dir),'seed':args.seed,'max_length':args.max_length,
        'pad_token_id':tokenizer.eos_token_id,'source':'c4_then_alpaca','alpaca_used':True,
        'tokenizer_files':{p.name:file_sha256(p) for p in args.model_dir.iterdir() if p.suffix in ('.json','.txt')},
        'preprocessor_sha256':file_sha256(__file__),'source_audit_sha256':file_sha256(root/'source_audit.json')}
    for name,train,alpha,ev in [('pruning','pruning','alpha','validation'),
                              ('c4_recovery','recovery','empty','validation'),
                              ('alpaca_recovery','alpaca_train','empty','alpaca_eval')]:
        dest=args.output/name;dest.mkdir()
        manifest=dict(shared,purpose=name,loss_on='response_and_eos' if name=='alpaca_recovery' else 'all_real_tokens',
                      splits={'train':splits[train],'alpha':splits[alpha],'eval':splits[ev]})
        (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    stats['alpaca']={'source_sha256':file_sha256(alpaca),'raw_rows':len(raw),'rejected':dict(rejected),
        'validation_fraction':args.alpaca_eval_fraction,'split_group':'normalized instruction+input'}
    (args.output/'preprocessing_report.json').write_text(json.dumps(stats,indent=2))
    db.close()


def _audit_norm(text):return ' '.join(text.casefold().split())
def _audit_words(text):return re.findall(r'\w+',text.casefold())
def _audit_sha(text):return hashlib.sha256(text.encode()).hexdigest()
def audit_corpus(args):
    from collections import Counter
    import pyarrow.parquet as pq
    import sqlite3,time
    ROOT=args.source_root;OUT=args.output;PROTOCOL=args.protocol
    OUT.mkdir(exist_ok=False)
    db=sqlite3.connect(OUT/'dedup.sqlite')
    db.execute('pragma journal_mode=WAL');db.execute('pragma synchronous=NORMAL')
    db.execute('create table docs(hash text primary key,role text,path text,line integer) without rowid')
    # 仅使用公开评测输入文本，不读取答案/评分来决定保留哪些训练文档。
    protected=set();files={}
    for item in json.loads(PROTOCOL.read_text())['tasks']:
        path=Path(item['local_file']);files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for row in pq.read_table(path).to_pylist():
            for key in ('question','passage','goal','ctx','sentence','fact1'):
                text=row.get(key)
                if isinstance(text,str):
                    tokens=_audit_words(text)
                    protected.update(tuple(tokens[i:i+13]) for i in range(len(tokens)-12))
    path=ROOT/'wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet'
    files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for row in pq.read_table(path).to_pylist():
        tokens=_audit_words(row['text']);protected.update(tuple(tokens[i:i+13]) for i in range(len(tokens)-12))
    counts=Counter();sources={};started=time.time()
    def status(state):
        (OUT/'audit_status.json').write_text(json.dumps({'state':state,'counts':dict(counts),
            'elapsed_seconds':time.time()-started},indent=2))
    for role in ('validation','alpha','pruning','recovery'):
        for path in sorted((ROOT/'c4/jsonl'/role).glob('*.json')):
            digest=hashlib.sha256();n=0
            with path.open('rb') as stream:
                for n,line in enumerate(stream,1):
                    digest.update(line);row=json.loads(line);text=row['text'];clean=_audit_norm(text)
                    counts[role+':raw']+=1
                    if not clean:counts[role+':empty']+=1;continue
                    key=_audit_sha(clean)
                    if db.execute('select 1 from docs where hash=?',(key,)).fetchone():
                        counts[role+':duplicate']+=1;continue
                    tokens=_audit_words(text)
                    if any(tuple(tokens[i:i+13]) in protected for i in range(len(tokens)-12)):
                        counts[role+':potential_eval_overlap']+=1;continue
                    db.execute('insert into docs values(?,?,?,?)',(key,role,str(path),n))
                    counts[role+':accepted']+=1
                    if n%10000==0:db.commit();status('auditing_'+role)
            db.commit();sources[str(path)]={'rows':n,'sha256':digest.hexdigest()}
            status('auditing_'+role)
    (OUT/'source_audit.json').write_text(json.dumps({'state':'completed','counts':dict(counts),
        'sources':sources,'evaluation_sources':files,'overlap_policy':'normalized word 13-gram match, conservative exclusion; not a semantic contamination guarantee',
        'dedup_policy':'casefold and whitespace normalized full-document SHA256; validation > alpha > pruning > recovery',
        'elapsed_seconds':time.time()-started},indent=2))
    db.close();status('completed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,default=HERE/'models/phi-2')
    p.add_argument('--protocol',type=Path,default=HERE/'evaluation_protocol.json')
    p.add_argument('--max-length',type=int,default=2048);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-per-task',type=int,default=768)
    p.add_argument('--alpha-per-task',type=int,default=64);p.add_argument('--eval-per-task',type=int,default=64)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--source-root',type=Path,default=Path('/adminGroup/datasets_source203/llm_pruning'))
    p.add_argument('--corpus-workers',type=int,default=8)
    p.add_argument('--corpus-root',type=Path,help='已完成 source_audit.json 的 C4/Alpaca 新配方目录')
    p.add_argument('--alpaca-source',type=Path,default=Path('/adminGroup/datasets_source203/llm_pruning/alpaca/alpaca_data.json'))
    p.add_argument('--corpus-alpha-samples',type=int,default=256)
    p.add_argument('--corpus-eval-samples',type=int,default=256)
    p.add_argument('--alpaca-eval-fraction',type=float,default=.05)
    args=p.parse_args()
    if args.audit_only:audit_corpus(args)
    elif args.corpus_root:prepare_corpus(args)
    else:prepare(args)


if __name__=='__main__':main()
