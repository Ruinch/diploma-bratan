"""V33 stages, write once; no automatic fitting, C search or app replacement."""
import argparse


def main():
    from .common import REPRESENTATIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','fit','complete-training','calibrate','evaluate'))
    p.add_argument('--representation',choices=REPRESENTATIONS);p.add_argument('--no-v25',action='store_true')
    args=p.parse_args()
    if args.stage=='prepare':
        from .data import prepare
        prepare()
    elif args.stage=='fit':
        if args.representation is None:p.error('fit requires --representation')
        from .training import fit
        fit(args.representation)
    elif args.stage=='complete-training':
        from .training import complete_training
        complete_training()
    elif args.stage=='calibrate':
        from .evaluation import calibrate_all
        calibrate_all()
    else:
        from .evaluation import evaluate_all
        evaluate_all(not args.no_v25)


if __name__=='__main__':main()
