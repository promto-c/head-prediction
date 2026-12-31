/** Overlap a bounded window of reads. Callers still verify and upload in
 * order. Drop consumed or skipped promises so their payloads can be freed. */
export function pipelinedLoader<T,R>(items:readonly T[],load:(item:T)=>Promise<R>,windowSize:1|2|4=2){
 const pending=new Map<number,Promise<R>>();
 return (index:number)=>{
  const current=pending.get(index)??load(items[index]);
  for(const i of pending.keys())if(i<=index||i>=index+windowSize)pending.delete(i);
  for(let i=index+1;i<Math.min(index+windowSize,items.length);i++){
   if(pending.has(i))continue;
   const task=Promise.resolve().then(()=>load(items[i]));
   // A later shard may fail before the consumer reaches it, or the
   // current upload may abort. Keep the original promise for the caller.
   void task.catch(()=>{});
   pending.set(i,task);
  }
  return current;
 };
}
