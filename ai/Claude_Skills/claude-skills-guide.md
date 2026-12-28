# Nine Claude skills: what they do and how to use them

These nine commands are **community skills**, not built-in Claude Code commands. A skill is a folder with a `SKILL.md` file of instructions that Claude loads when you type `/skill-name` or when your request matches its description. Each one has to be installed before its command works.

Checked on 2026-12-28. The example prompts are illustrations written for this guide; the output snippets show the kind of result to expect, not recorded runs.

## Overview

| Command | Use it when you have... | You get | Source |
|---|---|---|---|
| [`/humanizer`](#1-humanizer) | a draft that sounds like AI | a natural-sounding rewrite | [blader/humanizer](https://github.com/blader/humanizer) |
| [`/brainstorming`](#2-brainstorming) | a rough idea | an approved design document | [obra/superpowers](https://github.com/obra/superpowers) |
| [`/competitor-profiling`](#3-competitor-profiling) | competitor URLs | a structured profile of each | [coreyhaines31/marketingskills](https://github.com/coreyhaines31/marketingskills) |
| [`/meeting-insights-analyzer`](#4-meeting-insights-analyzer) | meeting transcripts | feedback on how you communicate | [ComposioHQ/awesome-claude-skills](https://github.com/ComposioHQ/awesome-claude-skills) |
| [`/youtube-transcript`](#5-youtube-transcript) | a YouTube link | the transcript as a file | [michalparkola/tapestry-skills-for-claude-code](https://github.com/michalparkola/tapestry-skills-for-claude-code) |
| [`/decision-mental-models`](#6-decision-mental-models) | a hard decision | the decision seen through 2-3 models | [arbazex on ClawHub](https://clawhub.ai/arbazex/decision-mental-models) |
| [`/kaizen`](#7-kaizen) | a slow or messy process | small, step-by-step improvements | [NeoLabHQ/context-engineering-kit](https://github.com/NeoLabHQ/context-engineering-kit) |
| [`/launch`](#8-launch) | a product or feature to release | a launch plan | [coreyhaines31/marketingskills](https://github.com/coreyhaines31/marketingskills) |
| [`/explain-simply`](#9-explain-simply) | a topic you don't understand | an explanation in layers | not found, see below |

Several authors publish skills under the same names, especially `kaizen` and `youtube-transcript`. The sources above are the best matches found, but your list may have meant other versions.

---

## 1. /humanizer

**What it does:** Rewrites English text that sounds AI-generated. It checks for 26 patterns based on Wikipedia's "Signs of AI writing", such as filler, promotional language and overused dashes. Give it a sample of your own writing and it will match your voice.

**Examples**

```text
/humanizer Rewrite this email:
We are thrilled to announce a game-changing update that empowers teams to
seamlessly unlock their full potential.
```

Possible result: *"We've released an update. You can now share a project with your whole team in one click."* (Claude needs to know the real feature; otherwise it should ask or stay general.)

```text
/humanizer Edit docs/blog-post.md. Match the style of docs/my-older-post.md.
```

**Watch out for:** It is written for English prose. Compare the result with your draft, because a rewrite can shift the meaning.

## 2. /brainstorming

**What it does:** Finds out what you really want before anything is built. Claude reads the existing project, asks questions, proposes approaches for you to choose from, and writes a design document for your approval. Only then does it move on to an implementation plan. It works for non-software plans too.

**Examples**

```text
/brainstorming I want an app that sorts news articles by topic.
```

Typical questions: Who will use it? Where do the articles come from? What should happen to an article that fits two topics?

```text
/brainstorming I have to give a 20-minute talk about machine learning to beginners.
```

**Watch out for:** Small, clear changes don't need it. It is part of the larger Superpowers plugin and hands over to that plugin's `writing-plans` skill.

## 3. /competitor-profiling

**What it does:** Turns a list of competitor websites into profiles that share one template, so you can compare them. It covers positioning, pricing, features, reviews and SEO, and keeps observed facts separate from its own inferences.

**Examples**

```text
/competitor-profiling Quick scan of https://competitor.example.
We sell invoicing software to freelancers. Focus on pricing.
```

```text
/competitor-profiling Deep profile of these three companies, plus a summary
of how they differ:
https://first.example
https://second.example
https://third.example
```

**Watch out for:** "Full profile" depends on your tools. It works best with the Firecrawl and DataForSEO connectors; with no SEO source, those metrics are marked unavailable. A profile is a snapshot, so note its date.

## 4. /meeting-insights-analyzer

**What it does:** Reads transcripts (`.txt`, `.md`, `.vtt`, `.srt`, `.docx`) and looks for patterns: how much you talk, filler words, hedging, interruptions, avoided conflict. It gives specific examples with what happened, why it matters and what to do better.

**Examples**

```text
/meeting-insights-analyzer Analyze all transcripts in ./meetings.
I am "Speaker 2". When did I avoid giving direct feedback?
```

Possible finding: *"At 14:32 you said 'maybe we could sort of look at the deadline'. More direct: 'We will miss the deadline. I suggest moving it to Friday.'"*

```text
/meeting-insights-analyzer Compare my speaking ratio in ./meetings/october
and ./meetings/november.
```

**Watch out for:** Transcripts need speaker labels, and timestamps help. They also contain other people's words, so check that you are allowed to process them.

## 5. /youtube-transcript

**What it does:** Downloads a video's subtitles with the `yt-dlp` tool. It tries human-made subtitles first, then auto-generated ones. If neither exists, it offers to transcribe the audio with Whisper, after asking you.

**Examples**

```text
/youtube-transcript https://www.youtube.com/watch?v=VIDEO_ID
Save it as plain text without timestamps.
```

```text
/youtube-transcript https://www.youtube.com/watch?v=VIDEO_ID
Then summarize the main points in 10 bullets.
```

**Watch out for:** It doesn't work for literally any video: private or blocked videos can fail, and auto-generated captions contain mistakes. The skill's automatic setup covers macOS, Linux and pip, so on Windows install `yt-dlp` first:

```powershell
pip install yt-dlp
```

## 6. /decision-mental-models

**What it does:** Examines a decision through the 2-3 most relevant models out of 20. The three in your list are:

| Model | Core question |
|---|---|
| First Principles | What do I know for certain, once I drop the assumptions? |
| Inversion | What would guarantee failure, and how do I avoid it? |
| Second-Order Thinking | And what happens after that? |

**Examples**

```text
/decision-mental-models Should I leave my job to go freelance?
I have 6 months of savings and one possible client.
```

How the models might apply:

- **First Principles:** You need a certain monthly income, not necessarily a full-time job.
- **Inversion:** Failure would come from running out of money with only one client. So find a second client before leaving.
- **Second-Order Thinking:** More freedom now, but later also time spent on sales, taxes and unpaid holidays.

```text
/decision-mental-models Use Inversion only: should we rewrite our old
application from scratch?
```

**Watch out for:** The result is only as good as the facts you give it. Include numbers, limits and deadlines. This entry is based on the skill's public listing, not its source file.

## 7. /kaizen

**What it does:** Applies the Japanese idea of continuous improvement: one small change, check it, then the next. This version has four pillars: continuous improvement, error-proof design, following established patterns, and building only what is needed.

**Examples**

```text
/kaizen Our release takes 3 hours and is mostly manual. Here are the steps: ...
Find the biggest delay and suggest one small change.
```

```text
/kaizen Improve src/report.py in small steps. Explain each one and run the
tests before moving on.
```

**Watch out for:** This version is aimed mainly at code and software design, though it also covers workflows. For a business process, describe the steps and how long each one takes.

## 8. /launch

**What it does:** Plans the release of a product or feature: early access, waitlists, announcements, Product Hunt, checklists and release notes. It divides channels into three groups (the "ORB" framework):

- **Owned:** your email list, blog, website
- **Rented:** social networks, app stores
- **Borrowed:** other people's audiences, such as podcasts and partners

**Examples**

```text
/launch We release a mobile budgeting app in 6 weeks. We have 400 email
subscribers and no ad budget. Make a week-by-week plan.
```

```text
/launch Are we ready to announce dark mode on Tuesday? Give me a checklist
and draft release notes.
```

**Watch out for:** It is written with SaaS (online software) products in mind. For marketing after the launch, the same author has a separate `marketing-ideas` skill.

## 9. /explain-simply

**What it does (according to your list):** Explains any topic in layers, from one line to as much depth as you want.

**No published skill with this exact name turned up**, so the behaviour below is not confirmed.

**Examples**

```text
/explain-simply What is a neural network?
```

Possible layers:

1. **One line:** A program that learns patterns from examples.
2. **Simple:** It makes a guess, sees how wrong it was, and adjusts itself. After many repeats the guesses improve.
3. **Deeper:** Layers of numbers called weights transform the input. Training changes the weights to reduce the error, using backpropagation and gradient descent.

```text
/explain-simply Explain Docker. Start with one line and go one level deeper
each time I say "more".
```

**Make your own:** Save this as `~/.claude/skills/explain-simply/SKILL.md`:

```markdown
---
name: explain-simply
description: Explains a topic in layers, from one line to full depth. Use when the user asks for a simple explanation.
---

Explain the topic the user gives in these layers:

1. One sentence without jargon.
2. A short paragraph with an everyday analogy.
3. How it really works, defining each new term.

Then offer to go deeper, and add one level each time the user asks.
Say where the analogy stops being accurate.
```

---

## Installing

Many of these repositories support the `skills` installer, which needs Node.js. For example:

```powershell
npx skills add blader/humanizer
```

```powershell
npx skills add coreyhaines31/marketingskills --skill launch
```

You can also copy a skill's folder by hand:

- `~/.claude/skills/<skill-name>/` makes it available in all your projects
- `.claude/skills/<skill-name>/` makes it available in one project

If you install a skill as part of a plugin, its command includes the plugin name, for example `/superpowers:brainstorming`.

**Before installing, read the `SKILL.md` and any scripts beside it.** A skill's instructions run with the access you give Claude, including your files and terminal.

## Combining them

- **New product:** `/brainstorming` → `/competitor-profiling` → `/launch` → `/humanizer` for the announcement
- **Learning from a video:** `/youtube-transcript` → `/explain-simply`
- **Better teamwork:** `/meeting-insights-analyzer` → `/kaizen` to work on one habit at a time
