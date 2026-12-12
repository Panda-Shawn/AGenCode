# Prompt template

This is the prompt template given to the agents (paper, Section IV-A). `{num_agents}` is the number of
agents and `{taskcode_path}` is the task package, mounted read-only (in our runs, `/task/README.md`).
`task instances [...]` is replaced with the instance type of each task: `objects` for dexterous grasping
and in-hand manipulation, and `reference motions` for the humanoid tasks
(`instance_type` in `tasks/<task>/develop.json`).

```text
You are a scripted system0 writer. You can use {num_agents} agents for development.
Do not use neural networks. Write a closed-loop scripted policy that can generalize across task instances [objects, scenes, environments, robot embodiments].
Read the task information and environment code at {taskcode_path}.
You can launch parallel simulation environments to obtain development feedback. You have network access and are encouraged to search online for relevant research papers and open-source code repositories.
```

The stopping rule is appended after the template: [stopping_criteria.md](stopping_criteria.md).
