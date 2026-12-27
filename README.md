# Document retrieval experiments

I wanted to know what happens to a code example when a long document is split into searchable chunks. A split in the wrong place can separate a function from the lines that explain it.

## Try the text processing tests

From the repository root, in a clean Python environment:

~~~sh
cd project-1-rag-pipeline
python -m pip install pytest structlog
python -m pytest tests/test_chunker.py -q
~~~

Start with [the chunker](project-1-rag-pipeline/src/chunker.py) and its [test cases](project-1-rag-pipeline/tests/test_chunker.py). They exercise paragraph boundaries, control characters and multiline code. Restoring an intact code block can exceed the target chunk length. I would measure that trade-off against retrieval quality before choosing a production limit.

## Larger system

The [pipeline directory](project-1-rag-pipeline) also contains producer, consumer, embedding and API code. These integrations have additional dependencies. Local text tests do not validate live Kafka delivery or retrieval quality.

## Related Portfolio Systems

- [Data Engineering Observability Platform](https://github.com/Snehabankapalli/data-engineering-observability-platform) — monitoring and alerting layer that sits on top of platforms like this
- [Modern Data Platform Migration](https://github.com/Snehabankapalli/modern-data-platform-migration) — batch migration patterns that complement this streaming system
- [Healthcare Data Lake](https://github.com/Snehabankapalli/hipaa-data-lake-aws) — regulated variant of this pipeline architecture for healthcare data
- [GenAI Data Engineering Portfolio](https://github.com/Snehabankapalli/genai-de-portfolio) — AI tooling for intelligent pipeline management

## Contributing

See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for setup and workflow.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sneha2095/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/Snehabankapalli)

## Full offline test suite

From `project-1-rag-pipeline` in a clean Python 3.11 or 3.12 environment:

~~~sh
python -m pip install -r requirements-test.txt
python -m pytest tests --cov=src --cov-fail-under=80
~~~

The tests follow a text file through publication and indexing, check citations against simulated retrieval results and verify how failures affect metrics. Kafka, Chroma and model calls are mocked. These checks measure code paths, not answer quality or live delivery.
