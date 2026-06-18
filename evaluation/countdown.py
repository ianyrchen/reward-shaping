"""Scoring utilities for the Countdown arithmetic task.

Reward design:
- 0.0 when answer tags are missing.
- format_score (default 0.1) for invalid/wrong equations in correct format.
- score (default 1.0) for valid equations hitting target exactly.
"""

import re
import random
import ast
import operator


def extract_solution(solution_str):
    """Extract the final `<answer>...</answer>` span from model output."""
    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, solution_str)
    matches = list(match)
    if matches:
        final_answer = matches[-1].group(1).strip()
    else:
        final_answer = None
    return final_answer


def validate_equation(equation_str, available_numbers):
    """Validate that equation uses exactly the provided numbers."""
    try:
        # Extract integer literals appearing in predicted equation.
        numbers_in_eq = [int(n) for n in re.findall(r'\d+', equation_str)]
        
        # Check if all numbers in equation are available
        available_numbers = sorted(available_numbers)
        numbers_in_eq = sorted(numbers_in_eq)
        
        # Sorted equality enforces both membership and exact multiplicity.
        return numbers_in_eq == available_numbers
    except:
        return False


def evaluate_equation(equation_str):
    """Evaluate arithmetic expression with a strict character whitelist."""
    try:
        # Permit only arithmetic symbols to reduce eval attack surface.
        allowed_pattern = r'^[\d+\-*/().\s]+$'
        if not re.match(allowed_pattern, equation_str):
            raise ValueError("Invalid characters in equation.")

        # Evaluate with no builtins and empty locals.
        result = eval(equation_str, {"__builtins__": None}, {})
        return result
    except Exception as e:
        return None


'''
def compute_score(solution_str, ground_truth, method='strict', format_score=0.1, score=1.):
    """The scoring function for countdown task.
    
    Args:
        solution_str: the solution text
        ground_truth: dictionary containing target number and available numbers
        method: the method to extract the solution
        format_score: the score for correct format but wrong answer
        score: the score for the correct answer
    """
    # `ground_truth` is expected to provide numeric target and available numbers.
    target = ground_truth['target']
    numbers = ground_truth['numbers']
    
    equation = extract_solution(solution_str=solution_str)
    # Sparse debug logging helps inspect occasional failures without flooding logs.
    do_print = random.randint(1, 64) == 1
    
    if do_print:
        print(f"--------------------------------")
        print(f"Target: {target} | Numbers: {numbers}")
        print(f"Extracted equation: {equation}")
        print(f"Solution string: {solution_str}")

    if equation is None:
        if do_print:
            print(f"No equation found")
        return 0
    
    # Check number usage constraints before numerical evaluation.
    if not validate_equation(equation, numbers):
        if do_print:
            print(f"Invalid equation")
        return format_score
        
    # Evaluate predicted equation and compare with target.
    try:
        result = evaluate_equation(equation)
        if result is None:
            if do_print:
                print(f"Could not evaluate equation")
            return format_score
            
        if abs(result - target) < 1e-5:  # Account for floating point precision
            if do_print:
                print(f"Correct equation: {equation} = {result}")
            return score
        else:
            if do_print:
                print(f"Wrong result: equation = {result}, target = {target}")
            return format_score
    except:
        if do_print:
            print(f"Error evaluating equation")
        return format_score 
'''

import json
from functools import lru_cache

@lru_cache(maxsize=65536)
def can_solve_tuple(numbers_tuple: tuple[int, ...], target_val: int) -> bool:
    if target_val in numbers_tuple:
        return True
    if len(numbers_tuple) < 2:
        return False

    n = len(numbers_tuple)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a = numbers_tuple[i]
            b = numbers_tuple[j]
            
            remaining = tuple(numbers_tuple[k] for k in range(n) if k != i and k != j)

            # +, *
            if i < j:
                if can_solve_tuple(tuple(sorted(remaining + (a + b,))), target_val):
                    return True
                if can_solve_tuple(tuple(sorted(remaining + (a * b,))), target_val):
                    return True
            
            # -
            if a - b > 0:
                if can_solve_tuple(tuple(sorted(remaining + (a - b,))), target_val):
                    return True
            # /
            if b != 0 and a % b == 0:
                if can_solve_tuple(tuple(sorted(remaining + (a // b,))), target_val):
                    return True
    return False


def can_solve(numbers_list: list[int], target_val: int) -> bool:
    return can_solve_tuple(tuple(sorted(numbers_list)), target_val)


def compute_score(response: str, ground_truth) -> float:



    gt_data = None
    if isinstance(ground_truth, dict):
        gt_data = ground_truth
    elif isinstance(ground_truth, str):
        try:
            gt_data = json.loads(ground_truth)
        except Exception:
            target_match = re.search(r"'target':\s*(\d+)", ground_truth)
            numbers_match = re.search(r"'numbers':\s*\[(.*?)\]", ground_truth)
            if target_match and numbers_match:
                gt_data = {
                    "target": int(target_match.group(1)),
                    "numbers": [int(x.strip()) for x in numbers_match.group(2).split(',') if x.strip()]
                }
    else:
        try:
            gt_data = {"target": ground_truth.target, "numbers": ground_truth.numbers}
        except Exception:
            return 0.0

    if not gt_data:
        return 0.0

    target = gt_data.get("target")
    initial_numbers = gt_data.get("numbers")

    if target is None or initial_numbers is None:
        return 0.0

    current_pool = list(initial_numbers)


    math_pattern = re.compile(r"(\d+)\s*([\+\-\*\/])\s*(\d+)\s*=\s*(\d+)")
    lines = response.split('\n')
    has_reached_target = False
    valid_equations_completed = 0
    corrupt_math_detected = False

    for line in lines:
        line = line.strip()
        match = math_pattern.search(line)

        if match:
            if has_reached_target:
                break

            num1 = int(match.group(1))
            op = match.group(2)
            num2 = int(match.group(3))
            claimed_result = int(match.group(4))


            temp_pool = list(current_pool)
            if num1 in temp_pool:
                temp_pool.remove(num1)
            else:
                corrupt_math_detected = True
                break
                
            if num2 in temp_pool:
                temp_pool.remove(num2)
            else:
                corrupt_math_detected = True
                break

            if op == '+':
                actual_result = num1 + num2
            elif op == '-':
                actual_result = num1 - num2
            elif op == '*':
                actual_result = num1 * num2
            elif op == '/':
                if num2 == 0 or num1 % num2 != 0:
                    corrupt_math_detected = True
                    break
                actual_result = num1 // num2
            else:
                corrupt_math_detected = True
                break

            if claimed_result != actual_result:
                corrupt_math_detected = True
                break

            current_pool = temp_pool + [claimed_result]
            valid_equations_completed += 1

            if claimed_result == target:
                has_reached_target = True

  
    if has_reached_target:
        return 1.0
    
    if valid_equations_completed == 0:
        if corrupt_math_detected:
            return 0.01
        return 0.0

    # valid steps but did not reach the target
    closest_distance = min(abs(num - target) for num in current_pool)
    
    # alpha = 0.08
    proximity_bonus = 0.08 / (1.0 + closest_distance)
    
    base_score = 0.02
    final_score = base_score + proximity_bonus
    return round(final_score, 4)