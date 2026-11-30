import argparse
from .config import load,merge
from .experiments import run


def main():
    p=argparse.ArgumentParser(prog='rebalance'); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('run'); a.add_argument('--config',default='configs/base.yaml'); a.add_argument('--output',default='outputs/synthetic'); a.add_argument('--scenario',action='append'); a.add_argument('--sweep',action='store_true'); a.add_argument('--phase',choices=['tuning','evaluation'],default='evaluation'); a.add_argument('--workers',type=int); a.add_argument('--days',type=int); a.add_argument('--replications',type=int); a.add_argument('--save-daily',action='store_true')
    a=sub.add_parser('calibrate'); a.add_argument('--input',help='Local FRN CSV/Parquet; otherwise download train split'); a.add_argument('--output',default='data/networks.json'); a.add_argument('--stores',type=int,default=5); a.add_argument('--per-city',type=int,default=3); a.add_argument('--min-days',type=int,default=14); a.add_argument('--seed',type=int,default=12); a.add_argument('--target-mean',type=float,default=20); a.add_argument('--scale',type=float); a.add_argument('--train-fraction',type=float,default=.75); a.add_argument('--cutoff'); a.add_argument('--city',action='append')
    replay = a.add_mutually_exclusive_group()
    replay.add_argument('--include-replay', action='store_true', help='Build date-aligned demand proxies after the calibration cutoff')
    replay.add_argument('--in-stock-replay', action='store_true', help='Select networks with complete, stockout-free evaluation dates')
    a=sub.add_parser('plot'); a.add_argument('--output',default='outputs/synthetic')
    args=p.parse_args()
    if args.command=='calibrate':
        from .calibration import read_frn,prepare_networks,write_calibration
        write_calibration(prepare_networks(read_frn(args.input),n=args.stores,per_city=args.per_city,seed=args.seed,min_days=args.min_days,target_mean=args.target_mean,scale=args.scale,train_fraction=args.train_fraction,cutoff=args.cutoff,cities=args.city,include_replay=args.include_replay,in_stock_replay=args.in_stock_replay),args.output)
    elif args.command=='plot':
        from .report import plot
        plot(args.output)
    else:
        c=load(args.config); ov={k:getattr(args,k) for k in ['workers','days','replications'] if getattr(args,k) is not None}
        if args.save_daily: ov['save_daily']=True
        c = merge(c, {'simulation': ov})
        # Explicit run options also take precedence over scenario-specific defaults.
        for scenario in c['scenarios'].values():
            if 'simulation' in scenario:
                scenario['simulation'].update(ov)
        run(c,args.output,args.scenario,args.sweep,args.phase)


if __name__=='__main__': main()
