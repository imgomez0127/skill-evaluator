# Skill Evaluator [WIP]

A lightweight workflow for evaluating agent skills against a qualitative
golden dataset.

Each example in the dataset pairs an input prompt with evaluation
criteria. An LLM-judge evaluates the agent's tool calls, thinking tokens,
and final output to determine whether the entire workflow meets those
criteria.

While currently built primarily for Antigravity, this workflow can
easily be extended to any agent harness that exposes the LLM's thinking
tokens and tool calls.
