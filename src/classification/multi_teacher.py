"""Controlled V2 continuation, using the existing grade trainer and its atomic epoch commits."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import math

import pandas as pd
import torch

from src.classification.distillation import CachedGradeDistillationLoss
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import LAST_CHECKPOINT, load_run, repair_epoch, write_run_metadata
from src.classification.multi_teacher_cache import BENCH, ROOT, benchmark, prepare, read_cache, roster, tensor_sha
from src.classification.presets import LENS_V2_KD_CONFIG
from src.classification.train_convnext_tiny_5class import run_five_class
from src.classification.train_lens_v4 import ranking
from src.eyepacs_paths import PROJECT_ROOT


@dataclass
class Continuation:
    arm: str
    smoke: bool = False
    pause: bool = False
    first_stale_epoch = 8
    clip = 1.0

    def __post_init__(self):
        if self.arm not in ('kd', 'ce') or (self.pause and not self.smoke):
            raise ValueError('Invalid continuation')
        self.root = ROOT / 'smoke' if self.smoke else ROOT
        self.directory = self.root / ('v2-' + self.arm + '-seed42')
        self.experiment = 'lens_v2_tiny_5class_' + ('multi_teacher_kd' if self.arm == 'kd' else 'ce_control')
        self.config = replace(
            LENS_V2_KD_CONFIG, training_mode='full_finetune', num_epochs=2 if self.smoke else 25,
            learning_rate=2e-5, weight_decay=.01, warmup_epochs=2, early_stopping_patience=6,
            random_seed=42, dataloader_seed=42, num_workers=0 if self.smoke else 3,
            kd_teacher_run=None, kd_temperature=2., kd_weight=.5 if self.arm == 'kd' else 0.,
        )

    @staticmethod
    def schedule(i):
        if i < 2:
            return (i+1)/2
        return .1 + .45 * (1 + math.cos(math.pi * (min(i,24)-1)/23))

    def protocol(self):
        g = benchmark()['models']['G']
        return dict(arm=self.arm, smoke=self.smoke, initialization=g['path'], sha256=g['sha256'],
                    source_epoch=72, benchmark=BENCH.name, first_stale_epoch=self.first_stale_epoch,
                    max_grad_norm=self.clip, cosine_floor=2e-6, schedule_epochs=25,
                    validation_images=self.val.image.tolist(), validation_patients=self.val.patient_id.tolist(),
                    validation_labels=self.val.level.tolist())

    def data(self):
        rows, digest = roster(self.smoke)
        self.val = rows['val']
        self.steps = math.ceil(len(rows['train'])/self.config.effective_batch_size)
        return pd.concat(rows.values()), digest

    def initialize(self, model, digest):
        source = self.protocol()
        path = PROJECT_ROOT / source['initialization']
        if sha256_file(path) != source['sha256']:
            raise ValueError('Student initialization changed')
        ck = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        if (ck['epoch'] != 72 or ck['split_sha256'] != digest or ck['model_name'] != self.config.model_name
                or ck['image_size'] != 512 or ck['preprocessing'] != self.config.preprocessing):
            raise ValueError('Student checkpoint mismatch')
        model.load_state_dict(ck['model_state_dict'], strict=True)

    def loss(self, frame, digest, device):
        q = read_cache(self.root/'cache', frame, digest)
        criterion = CachedGradeDistillationLoss(
            (frame.image+'.jpeg').tolist(), frame.level.tolist(), q, self.config.kd_temperature, self.config.kd_weight)
        return criterion.to(device), dict(benchmark=BENCH.name, q_sha256=tensor_sha(q),
            sources={k:v['sha256'] for k,v in benchmark()['models'].items()},
            target='softmax(log(mean(G,D,F,C probabilities))/T)', view='unaugmented to augmented, same eye')

    def record(self, epoch, batches, validation, optimizer, model):
        logits, labels, names = zip(*batches)
        y = torch.cat(labels)
        if (y.tolist() != self.val.level.tolist()
                or [name for batch in names for name in batch] != (self.val.image+'.jpeg').tolist()):
            raise ValueError('Validation identity mismatch')
        steps = {int(state['step'].item()) for state in optimizer.state.values()}
        if steps != {epoch*self.steps}:
            raise RuntimeError(f'Unexpected optimizer steps {steps}')
        z = torch.cat(logits)
        validation.append(z)
        norms = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm().item()
        if not 0 < norms <= self.clip + 1e-4:
            raise RuntimeError(f'Invalid gradient norm after clipping {norms}')
        return dict(ranking(z, y.numpy()), optimizer_updates=steps.pop(), last_grad_norm=norms,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

    def run(self):
        resume = self.directory.exists()
        if resume and (self.directory/LAST_CHECKPOINT).exists():
            meta, state, restore = load_run(self.directory)
            self.data()
            if (meta['paired'] != self.protocol() or meta['experiment'] != self.experiment
                    or meta['resume_training'] != json.loads(json.dumps(asdict(self.config)))):
                raise ValueError('Incompatible continuation')
            if (state['checkpoint']['epoch'] == self.config.num_epochs
                    or state['early_stopping']['stale_epochs'] >= self.config.early_stopping_patience):
                if restore:
                    write_run_metadata(self.directory, meta)
                repair_epoch(self.directory, state)
                print(f'Skipping completed {self.directory.name}')
                return
            del state
        torch.cuda.reset_peak_memory_stats()
        run_five_class(self.directory, self.experiment, 'clean_dataset', config=self.config,
                       resume=resume, paired=self)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['cache','kd','ce','report'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    root = ROOT/'smoke' if args.smoke else ROOT
    if args.stage == 'cache':
        folder = root/'cache'
        if args.smoke and not (folder/'batches/00000.pt').exists() and not (folder/'train.pt').exists():
            prepare(folder, True, stop_after=1)
            first = (folder/'batches/00000.pt').stat().st_mtime_ns
            count = prepare(folder, True)
            if count != 2 or (folder/'batches/00000.pt').stat().st_mtime_ns != first:
                raise RuntimeError('Cache restart repeated inference')
        else:
            prepare(folder, args.smoke)
        from src.classification.multi_teacher_report import references
        rows, digest = roster(args.smoke)
        references(rows['val'])
        plan = dict(benchmark=BENCH.name, split_sha256=digest, smoke=args.smoke,
                    q_sha256=tensor_sha(read_cache(folder, rows['train'], digest)), arms={})
        for arm in ('kd','ce'):
            run = Continuation(arm,args.smoke)
            run.data()
            plan['arms'][arm] = dict(config=asdict(run.config), experiment=run.experiment,
                                     updates_per_epoch=run.steps, protocol=run.protocol())
        if (root/'config.json').exists():
            if json.loads((root/'config.json').read_text()) != json.loads(json.dumps(plan)):
                raise ValueError('Queue inputs or settings changed')
        else:
            write_run_metadata(root,plan)
    elif args.stage == 'report':
        from src.classification.multi_teacher_report import compare
        compare(root, args.smoke)
    else:
        run = Continuation(args.stage, args.smoke)
        if args.smoke and args.stage == 'kd' and not (run.directory/LAST_CHECKPOINT).exists():
            Continuation('kd', True, pause=True).run()
        run.run()


if __name__ == '__main__':
    main()
