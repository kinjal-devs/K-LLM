from kllm.grpo import verify_numeric, group_advantages

def test_numeric_verifier():
    assert verify_numeric("The answer is 12.","12")
    assert not verify_numeric("The answer is 13.","12")
    assert not verify_numeric("I do not know.","12")

def test_group_advantages_centered():
    values=group_advantages([0,1,0,1])
    assert abs(values.mean().item())<1e-6
