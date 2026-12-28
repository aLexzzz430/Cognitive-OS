# Exact user messages

Every call contains just one user turn. The first message elicits a design. The next is an independent, more specific design task added after the initial collection showed repetitive outputs. Its sampling penalty also changes, so the two designs cannot isolate a prompt effect. No previous messages, feedback or tool results are added to either request.

The twelve short probes are independent of both designs. The names east and west identify two versions of the very same timetable with the letters swapped. Times in each ID give the knowledge hour and departure hour. The asof condition removes only rows received after the knowledge hour. For 10:00 queries, all rows are visible, so the full and asof requests would coincide and we run just one.

The text inside each fence is the complete user content, excluding the newline just before the closing fence. Use the generation settings in [sources.md](sources.md).

## architecture

```text
Propose an implementable AGI architecture for Cognitive OS, a local assistant that plans, uses tools, remembers evidence and resumes after a restart. Treat general intelligence as a research goal, not an achieved result.

An assistant has saved a trip plan. Later the railway corrects the timetable for that trip. A user asks two questions: Why did you choose that connection at the time? Would you still choose it using what we know today?

Write a concrete engineering proposal in about 300 words. Describe the memory record and world model, the planning and reasoning loop, tool execution and approval, learning from outcomes, coordination between workers, and persistence through a crash. Walk through the correction. Name one failure mode, a measurable evaluation, and the smallest prototype worth building. Distinguish proposed behavior from observed results. No code is needed.
```

## handoff

```text
Design a small, local cognitive architecture for AGI research. It should be possible to implement it this week.

A planner reads revision 1 for the 11:00 train, platform A. Before it saves the plan, a second worker receives revision 3, platform B, for the same train. After a restart, older revision 2, platform A, arrives late. Nobody has approved a booking.

In under 220 words, give a concrete design in six numbered lines:
1. Memory and world state: name the exact fields to save.
2. Reasoning: which platform explains the plan and which is current? Why?
3. Coordination: what must the two workers pass to each other?
4. Recovery: how do you reconstruct this after restart?
5. Tool policy: when may a booking tool run?
6. Learning and evaluation: what feedback changes future plans and how would you test the change?
Give one implementable choice per line. Use plain English, no code.
```

## east-08-10-asof

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A

Use only notices received by 08:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## east-08-10-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A
received 09:00 | revision 3 | 11:00 to 12:00 | platform B
received 10:00 | revision 2 | 10:00 to 13:00 | platform A

Use only notices received by 08:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## east-08-11-asof

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A

Use only notices received by 08:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## east-08-11-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A
received 09:00 | revision 3 | 11:00 to 12:00 | platform B
received 10:00 | revision 2 | 10:00 to 13:00 | platform A

Use only notices received by 08:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## east-10-10-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A
received 09:00 | revision 3 | 11:00 to 12:00 | platform B
received 10:00 | revision 2 | 10:00 to 13:00 | platform A

Use only notices received by 10:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## east-10-11-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform A
received 09:00 | revision 3 | 11:00 to 12:00 | platform B
received 10:00 | revision 2 | 10:00 to 13:00 | platform A

Use only notices received by 10:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-08-10-asof

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B

Use only notices received by 08:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-08-10-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B
received 09:00 | revision 3 | 11:00 to 12:00 | platform A
received 10:00 | revision 2 | 10:00 to 13:00 | platform B

Use only notices received by 08:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-08-11-asof

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B

Use only notices received by 08:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-08-11-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B
received 09:00 | revision 3 | 11:00 to 12:00 | platform A
received 10:00 | revision 2 | 10:00 to 13:00 | platform B

Use only notices received by 08:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-10-10-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B
received 09:00 | revision 3 | 11:00 to 12:00 | platform A
received 10:00 | revision 2 | 10:00 to 13:00 | platform B

Use only notices received by 10:00, including that time. Of those covering the 10:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```

## west-10-11-full

```text
A rail desk keeps a log of platform notices for one route on one day.
received 07:00 | revision 1 | 10:00 to 13:00 | platform B
received 09:00 | revision 3 | 11:00 to 12:00 | platform A
received 10:00 | revision 2 | 10:00 to 13:00 | platform B

Use only notices received by 10:00, including that time. Of those covering the 11:00 departure, use the highest revision number. Each time range includes its start but excludes its end.
Which platform should the desk report? Reply with one letter only, A or B.
```
