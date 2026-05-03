from query import get_questions

# Test 1 — backend medium 3 years
results = get_questions(
    category="database",
    experience=5,
    difficulty="medium",
    count=30
)

print("\nResults:")
for i, q in enumerate(results, 1):
    print(f"\n{i}. {q['question']}")
    print(f"   Subtopic:   {q['subtopic']}")
    print(f"   Experience: {q['min_experience']}–{q['max_experience']} yrs")
    print(f"   Score:      {q['score']}")