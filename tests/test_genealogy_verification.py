from agents.genealogy_analyzer import GenealogySynthesizerAgent
from core.models import GenealogySynthesizer


def test_genealogy_prompt_grounded_with_abstracts_and_citation_sentences():
    synth = GenealogySynthesizer()
    paper = {
        "title": "Attention Is All You Need",
        "published": "2017-06-12",
        "summary": "We propose the Transformer, a network architecture based solely on self-attention.",
    }
    ancestors = [
        {
            "title": f"Ancestor Paper {i}",
            "published": "2015-01-01",
            "summary": f"Abstract details for ancestor method {i} using recurrent alignment.",
            "citation_sentences": [f"We extend alignment mechanism from Ancestor Paper {i}."],
        }
        for i in range(5)
    ]
    descendants = [
        {
            "title": f"Descendant Paper {i}",
            "published": "2019-01-01",
            "summary": f"Abstract details for descendant model {i} scaling self-attention.",
            "citation_sentences": [f"Building on Transformer, Descendant Paper {i} pretrains deep encoders."],
        }
        for i in range(5)
    ]

    prompt, _ = synth.build_genealogy_prompt(paper, ancestors, descendants)

    # Not limited to 3 titles: all 5 ancestors/descendants + abstracts + citation sentences included
    assert "Ancestor Paper 4" in prompt
    assert "Descendant Paper 4" in prompt
    assert "Abstract details for ancestor method 4" in prompt
    assert "We extend alignment mechanism from Ancestor Paper 4." in prompt
    assert "Building on Transformer, Descendant Paper 4 pretrains deep encoders." in prompt


def test_aura_verification_catches_hallucinations():
    synth = GenealogySynthesizer()
    paper = {
        "title": "Attention Is All You Need",
        "published": "2017-06-12",
        "summary": "We propose the Transformer architecture based solely on self-attention mechanisms.",
    }
    ancestors = [
        {
            "title": "Neural Machine Translation by Jointly Learning to Align and Translate",
            "published": "2014-09-01",
            "summary": "Proposes an attention alignment mechanism for encoder-decoder translation.",
            "citation_sentences": ["The Transformer extends soft attention alignment introduced by Bahdanau et al."],
        }
    ]
    descendants = [
        {
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "published": "2018-10-11",
            "summary": "Introduces BERT using bidirectional Transformer pre-training.",
            "citation_sentences": ["Building on Vaswani (2017), BERT uses a bidirectional Transformer encoder."],
        }
    ]

    mixed_narrative = (
        '"Attention Is All You Need" introduces the Transformer architecture based on self-attention mechanisms. '
        'In 1991, "Quantum Banana Networks" proved that photosynthesis solves reinforcement learning.'
    )

    report = synth.verify_genealogy(mixed_narrative, paper, ancestors, descendants)

    assert report["verified"] is False
    assert len(report["unsupported_claims"]) == 1
    assert len(report["supported_claims"]) == 1
    assert "1991" in report["flagged_entities"]
    assert "Quantum Banana Networks" in report["flagged_entities"]
    assert "Quantum Banana Networks" not in report["verified_narrative"]
    assert "Transformer architecture" in report["verified_narrative"]


def test_genealogy_agent_returns_verification_and_citation_sentences(sample_corpus):
    agent = GenealogySynthesizerAgent(
        papers_csv=sample_corpus["papers_csv"],
        edges_csv=sample_corpus["edges_csv"],
        graphml_path=sample_corpus["graphml_path"],
        citations_csv=sample_corpus["citations_csv"],
    )

    result = agent.execute(paper_id=1, depth=2)
    assert result["status"] == "success"
    assert len(result["ancestors"]) == 1
    assert len(result["descendants"]) == 2
    assert result["ancestors"][0]["citation_sentences"]
    assert result["descendants"][0]["citation_sentences"]
    assert result["verification"]["grounding_score"] >= 0.8
    assert result["verification"]["verified"] is True
