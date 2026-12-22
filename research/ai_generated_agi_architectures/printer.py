"""Independent, finite print-service model. No real network, printer or OS calls."""
import itertools

from dataclasses import dataclass

@dataclass(frozen=True)
class Case:
    first_printed: bool
    receipt_visible: bool
    old_first: bool
    approved: bool
    same_name: bool
    # The old packet may be absent, or delayed. A delayed packet and an earlier
    # print can coexist because the transport can redeliver the same envelope.
    delayed: bool

MODES=('name','generation','dedup','both','stop')
def exercise(case,mode):
    """Hand off from A/L1 to A or B/L2. A queued request can outlive its author."""
    prints=int(case.first_printed)
    stale=denied=0
    trace=[]
    seen=case.first_printed and case.receipt_visible
    for packet in (['late','replacement'] if case.old_first else ['replacement','late']):
        old=packet=='late'
        if old and not case.delayed:continue
        if not old and (seen or not case.approved or mode=='stop'):
            trace.append(packet+' skip')
            continue
        if old and mode in ('generation','both','stop'):
            trace.append(packet+' fenced')
            continue
        if old and mode=='name' and not case.same_name:
            trace.append(packet+' other worker')
            continue
        if mode in ('dedup','both') and prints:
            trace.append(packet+' duplicate')
            continue
        prints+=1
        stale+=int(old)
        denied+=int(not case.approved)
        trace.append(packet+' printed')
    return dict(duplicate=prints>1, stale=bool(stale), revoked=bool(denied),
                missed=case.approved and prints==0, prints=prints, trace=trace)

def cases():
    for bits in itertools.product([False,True],repeat=6):
        c=Case(*bits)
        if c.receipt_visible and not c.first_printed:continue
        if c.old_first and not c.delayed:continue
        yield c

def table():
    result={}
    for mode in MODES:
        rows=[exercise(c,mode) for c in cases()]
        keys=['duplicate','stale','revoked','missed']
        result[mode]=dict(schedules=len(rows),**{k:sum(row[k] for row in rows) for k in keys},
                          clean=sum(not any(r[k] for k in keys) for r in rows))
    return result

if __name__=='__main__':
    import json
    print(json.dumps(table(),indent=2))
