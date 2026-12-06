"""Voice training: turn many recordings of one speaker into a trained voice.

Three things live here, all independent of any one engine:

* ``datasets``    recordings + transcripts, cut into clean clips with a held-out part
* ``runs``        a training job, run by a *trainer* in that trainer's own environment
* ``evaluation``  render the same lines with several candidates (engines, trained
                  checkpoints) and score each against the real speaker

A trainer (``trainers/``) is the only engine-specific part. It says how to set up
its environment, how to launch training on a prepared dataset, how to read its
progress, and what the studio's engine needs to speak with a checkpoint.
"""
