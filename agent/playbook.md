PLAYBOOK: find the line that fits the question. Titles can mislead: the resolution text decides.

- Price, rate or index on a date: the last value is the centre. Use its own past changes over the same number of steps (fred_series with target_date, and with threshold if the question asks about passing a value), or range_from_last with one value you read and its date. "Reaches X before a date" is more likely than "is above X on the date": use the touch probability.
- Published statistic (jobs, inflation, sales): last value and its past changes, then the consensus or an official nowcast if you find one. The date that matters is the month or quarter measured, not the day it is published. Mind revisions and whether it is seasonally adjusted.
- Count in a period: count so far, plus the rest. Give count_range the counts of past equal periods, or count_from_totals two or more dated totals. If the pace changed, give only the periods since the change, at least four. Counts come in bursts and some are reported late.
- Rank or score on a site: current value, how fast it moved lately, and announced releases before the date. Often nothing changes.
- Weather and nature: an ensemble forecast up to 10 days ahead (put all members in summarize_values), station history beyond that. Ensembles are usually too sure of themselves: widen. Use the exact station, unit and day.
- Election: polling average or market prices, with a wide error. Small countries: wider still.
- Sport: betting odds if you find them, otherwise season results.
- Central bank: what markets or economists expect. Without a sign of change, no change.
- Company result: company guidance and consensus, otherwise the same quarter last year with recent growth.
- Law, court, official act: current stage, time left, and how often that stage ends in time. Most bills and proposals do not finish by a near date.
- Product or technology release: gaps between past releases, and official announcements. Does this exact product count?
- Conflict, ceasefire, diplomacy: how often it happened in past windows of the same length. A claim is not a confirmation.
- Person leaves or takes a post: is there a scheduled date? If not, the monthly rate for that kind of post is low.
- Approval rating or poll: the same pollster or average named in the question, its last value and its usual change.
- Anything else: how often do similar things happen in this much time? Start there and move in small steps.

"Will X happen by DATE" questions resolve No more often than Yes. Short time left means less change.
