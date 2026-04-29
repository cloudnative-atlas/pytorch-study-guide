# Python Jargon Buster and Keyword Reference
## Every Term You Need to Know, Explained with Examples

---

## How to Use This Guide

This reference is organized into three major sections. Section A covers every single Python keyword — the reserved words that Python uses for its grammar and that you cannot use as variable names. Section B covers programming terminology and jargon — words like "mutable," "iterable," "polymorphism," and "closure" that appear constantly in tutorials and documentation but are rarely explained clearly. Section C is a quick reference of common abbreviations and acronyms you will encounter in Python and machine learning code.

Every term includes a plain English explanation, a minimal code example, and a note on where the concept matters in practice.

---

# SECTION A: EVERY PYTHON KEYWORD

Python has 35 reserved keywords (as of Python 3.12). These are words that Python uses for its own grammar, meaning you cannot use them as variable names, function names, or any other identifier. If you try to name a variable `class` or `return`, Python will throw a SyntaxError.

The keywords are grouped below by their purpose.

---

## A.1 Value Keywords

### True

`True` is a boolean constant representing truth. It is one of only two values of the `bool` type. In numeric contexts, `True` behaves like the integer 1. You do not create `True` — it already exists. Comparison operations (like `==`, `>`, `<`) and logical operations (like `and`, `or`) produce `True` or `False` as their result.

```python
is_training = True
print(type(is_training))     # <class 'bool'>
print(True + True)           # 2 (because True equals 1 in arithmetic)
print(5 > 3)                 # True (comparison produces a boolean)
```

### False

`False` is the boolean constant representing falsehood. In numeric contexts, `False` behaves like the integer 0. Together with `True`, these are the only two boolean values.

```python
use_gpu = False
print(False + 1)             # 1 (False equals 0)
print(10 == 20)              # False
```

### None

`None` is Python's way of representing "nothing" or "no value." It is the sole value of the `NoneType` type. Functions that do not explicitly return a value automatically return `None`. You use `None` as a placeholder when a value has not been set yet, when a function has no meaningful return value, or as a default argument to signal "no argument provided."

```python
result = None                        # "We don't have a result yet"
print(type(result))                  # <class 'NoneType'>
print(result is None)                # True — always use 'is' to check for None, not '=='

def greet(name):
    print(f"Hello, {name}")
    # No return statement, so Python returns None

return_value = greet("Alice")        # Prints "Hello, Alice"
print(return_value)                  # None

# Common pattern: optional parameter with None default
def load_model(path, device=None):
    if device is None:
        device = "cpu"               # Use default if nothing was provided
    print(f"Loading to {device}")
```

The key rule is that you should always check for `None` using `is None` or `is not None`, never using `== None`. The `is` operator checks identity (whether two names point to the exact same object in memory), and since there is only one `None` object in all of Python, `is` is both faster and more correct.

---

## A.2 Logical Operator Keywords

### and

`and` is a logical operator that returns `True` only if both sides are true. If the left side is false, Python does not even evaluate the right side (this is called **short-circuit evaluation**). In non-boolean contexts, `and` returns the first falsy value it encounters, or the last value if all are truthy.

```python
x = 5
if x > 0 and x < 10:
    print("x is between 0 and 10")   # This runs because both conditions are True

# Short-circuit: Python doesn't evaluate the right side if the left is False
result = False and print("This never runs")   # print() is never called
```

### or

`or` returns `True` if at least one side is true. It short-circuits by returning the first truthy value. This makes `or` useful for providing fallback values.

```python
name = ""                            # Empty string is falsy
display_name = name or "Anonymous"   # Uses "Anonymous" because name is falsy
print(display_name)                  # "Anonymous"

# With actual booleans
has_gpu = False
has_tpu = True
can_accelerate = has_gpu or has_tpu  # True
```

### not

`not` inverts a boolean value. `not True` gives `False`, and `not False` gives `True`. It also works with truthy and falsy values.

```python
is_training = True
is_evaluating = not is_training      # False

my_list = []
if not my_list:                      # "if the list is empty" (empty list is falsy)
    print("List is empty!")

# In PyTorch, you'll see patterns like:
# if not torch.cuda.is_available():
#     print("Warning: GPU not available")
```

---

## A.3 Control Flow Keywords

### if, elif, else

These three keywords work together to create conditional branches. Python evaluates the `if` condition first. If it is `True`, the indented block runs and all `elif` and `else` blocks are skipped. If the `if` condition is `False`, Python moves to the first `elif` (short for "else if") and checks its condition. This continues until a condition is `True` or the `else` block is reached. The `else` block has no condition — it catches everything that was not caught above.

```python
temperature = 35

if temperature > 40:
    status = "overheating"
elif temperature > 30:
    status = "warm"             # This runs because 35 > 30
elif temperature > 20:
    status = "normal"
else:
    status = "cold"

print(status)                   # "warm"
```

You can have as many `elif` blocks as you want, but only one `if` and one optional `else`. The `else` is not required — if you omit it and no condition is True, nothing happens.

### for

`for` creates a loop that iterates over a sequence (list, tuple, string, range, dictionary, file, or any iterable). On each iteration, the loop variable is assigned the next value from the sequence, and the indented body runs.

```python
# Iterating over a list
colors = ["red", "green", "blue"]
for color in colors:
    print(color)                # Prints each color, one per line

# Iterating over a range of numbers
for i in range(5):              # 0, 1, 2, 3, 4
    print(i, end=" ")
print()                         # Output: 0 1 2 3 4

# Iterating over a dictionary
config = {"lr": 0.001, "epochs": 50}
for key, value in config.items():
    print(f"{key} = {value}")

# Iterating over a string (character by character)
for char in "hello":
    print(char, end="-")        # h-e-l-l-o-
```

### while

`while` creates a loop that runs as long as its condition is `True`. The condition is checked before each iteration. If the condition is `False` from the start, the body never runs. You must ensure that something inside the loop eventually makes the condition `False`, or you get an infinite loop.

```python
count = 0
while count < 5:
    print(count, end=" ")       # 0 1 2 3 4
    count += 1                  # Without this, the loop would run forever

# while True creates an intentional infinite loop (exit with break)
attempts = 0
while True:
    attempts += 1
    if attempts >= 3:
        print("Maximum attempts reached")
        break                   # Exit the loop
```

### break

`break` immediately exits the innermost loop that contains it. The program continues with the first statement after the loop. It is commonly used to stop a loop early when a condition is met, such as early stopping in training when the loss is low enough.

```python
for number in range(100):
    if number > 5:
        print(f"Stopping at {number}")
        break                   # Exits the for loop
    print(number, end=" ")      # 0 1 2 3 4 5
```

### continue

`continue` skips the rest of the current iteration and jumps back to the top of the loop for the next iteration. It does not exit the loop — it just skips ahead.

```python
for i in range(10):
    if i % 2 == 0:
        continue                # Skip even numbers
    print(i, end=" ")           # 1 3 5 7 9
```

### pass

`pass` is a statement that does absolutely nothing. It exists because Python requires at least one statement in every indented block (after `if`, `for`, `def`, `class`, etc.). When you want an empty block as a placeholder, you use `pass`. It is commonly used when you are sketching out the structure of code and have not implemented the body yet.

```python
# Placeholder for a class you'll fill in later
class MyModel:
    pass

# Placeholder for a function
def train():
    pass                        # TODO: implement training logic

# Ignoring a specific exception
try:
    risky_operation()
except SomeError:
    pass                        # Intentionally ignoring this error
```

---

## A.4 Function Keywords

### def

`def` defines a new function. The word comes from "define." Everything indented under the `def` line becomes the function's body. The function does not run when defined — it only runs when you call it by name with parentheses.

```python
def add(a, b):                  # Define a function named 'add'
    return a + b                # The body

result = add(3, 5)              # Call the function — now the body runs
print(result)                   # 8
```

### return

`return` exits a function and sends a value back to the caller. When Python encounters `return`, it immediately stops executing the function's body and gives the specified value to whoever called the function. If you use `return` without a value, or if the function ends without any `return` statement, it returns `None`.

```python
def square(x):
    return x * x               # Sends x*x back to the caller

result = square(7)              # result is now 49

def check_positive(x):
    if x > 0:
        return True             # Function exits here if x > 0
    return False                # Only reached if x <= 0

# Returning multiple values (actually returns a tuple)
def get_stats(numbers):
    return min(numbers), max(numbers), sum(numbers) / len(numbers)

lo, hi, avg = get_stats([4, 8, 15, 16, 23, 42])
print(f"min={lo}, max={hi}, avg={avg:.1f}")
```

### lambda

`lambda` creates a small, unnamed (anonymous) function in a single expression. A lambda can take any number of arguments but can contain only one expression (not statements like `if`, `for`, or `print`). The result of that expression is automatically returned.

The name "lambda" comes from lambda calculus, a mathematical system for expressing computation. You do not need to know lambda calculus to use Python lambdas — just think of them as shorthand for tiny functions.

```python
# These two are equivalent:
def double(x):
    return x * 2

double_lambda = lambda x: x * 2

print(double(5))               # 10
print(double_lambda(5))        # 10

# Lambdas are most useful as quick arguments to other functions:
numbers = [3, 1, 4, 1, 5, 9]
sorted_numbers = sorted(numbers, key=lambda x: -x)   # Sort descending
print(sorted_numbers)          # [9, 5, 4, 3, 1, 1]

# Lambda with multiple arguments
add = lambda a, b: a + b
print(add(3, 5))               # 8
```

### yield

`yield` is used inside a function to turn it into a **generator function**. When a generator function is called, it does not run its body immediately. Instead, it returns a generator object. Each time you request the next value (via `next()` or a `for` loop), the function runs until it hits `yield`, produces that value, and then pauses. The next time you request a value, it resumes from exactly where it left off.

Think of `yield` as a "pausable return." `return` exits the function permanently, but `yield` pauses it temporarily.

```python
def countdown(n):
    while n > 0:
        yield n                 # Produce n, then pause
        n -= 1                  # When resumed, continue from here

# Using in a for loop:
for number in countdown(5):
    print(number, end=" ")      # 5 4 3 2 1

# What happens step by step:
gen = countdown(3)
print(next(gen))                # 3 — runs until first yield
print(next(gen))                # 2 — resumes from where it paused
print(next(gen))                # 1 — resumes again
# next(gen) would raise StopIteration — the function finished
```

### global

`global` declares that a variable inside a function refers to the module-level (global) variable of the same name, rather than creating a new local variable. Without `global`, assigning to a variable inside a function always creates a new local variable, even if a global variable with the same name exists.

```python
counter = 0                     # Global variable

def increment():
    global counter              # "I mean the global one, not a new local one"
    counter += 1

increment()
increment()
print(counter)                  # 2

# Without 'global', you'd get an UnboundLocalError because Python would
# think you're trying to read a local variable before assigning it.
```

In practice, using `global` is discouraged because it makes code harder to understand and debug. It is better to pass values as function arguments and return results. However, you may encounter it in legacy code or simple scripts.

### nonlocal

`nonlocal` is similar to `global` but for nested functions. It tells Python that a variable in an inner function refers to a variable in the enclosing (outer) function, not a new local variable. This is used in closures, which are functions that "remember" values from their enclosing scope.

```python
def make_counter():
    count = 0                   # Variable in the outer function

    def increment():
        nonlocal count          # "I mean the 'count' from the outer function"
        count += 1
        return count

    return increment

counter = make_counter()
print(counter())                # 1
print(counter())                # 2
print(counter())                # 3
# The inner function 'remembers' and modifies the outer function's 'count'
```

---

## A.5 Class Keywords

### class

`class` defines a new class (a blueprint for creating objects). The indented block after the `class` line contains the class's methods (functions) and class attributes (shared variables). Classes are the foundation of object-oriented programming.

```python
class Dog:
    species = "Canis familiaris"  # Class attribute — shared by all dogs

    def __init__(self, name):    # Constructor — runs when creating a new dog
        self.name = name         # Instance attribute — unique to each dog

    def bark(self):              # Instance method
        return f"{self.name} says Woof!"

my_dog = Dog("Rex")             # Create an instance
print(my_dog.bark())            # "Rex says Woof!"
```

### self

`self` is not technically a keyword (you will not find it in Python's keyword list), but it is so fundamental and universal that it belongs here. `self` is the conventional name for the first parameter of every instance method in a class. It refers to the specific instance (object) that the method is being called on.

When you write `my_dog.bark()`, Python automatically translates this to `Dog.bark(my_dog)` behind the scenes. The `my_dog` object is passed as the `self` parameter. This is how the method knows which dog's name to use.

```python
class Circle:
    def __init__(self, radius):
        self.radius = radius    # self.radius = "MY radius" (this specific circle's)

    def area(self):
        return 3.14159 * self.radius ** 2   # Uses THIS circle's radius

c1 = Circle(5)
c2 = Circle(10)
print(c1.area())                # 78.5 — uses c1's radius (5)
print(c2.area())                # 314.2 — uses c2's radius (10)
```

### super

`super()` returns a temporary object that allows you to call methods from the parent class. The most common use is calling the parent's `__init__` method from a child class's `__init__`, ensuring that the parent's setup code runs before the child adds its own setup. In PyTorch, every `nn.Module` subclass must call `super().__init__()` — without it, the model's parameter tracking system will not initialize, and nothing will work.

```python
class Animal:
    def __init__(self, name):
        self.name = name
        print(f"Animal.__init__ called for {name}")

class Dog(Animal):
    def __init__(self, name, breed):
        super().__init__(name)   # Call Animal's __init__ first
        self.breed = breed       # Then add Dog-specific setup
        print(f"Dog.__init__ called for {name} ({breed})")

rex = Dog("Rex", "Labrador")
# Output:
# Animal.__init__ called for Rex
# Dog.__init__ called for Rex (Labrador)
```

---

## A.6 Import Keywords

### import

`import` loads a module (a `.py` file or a built-in library) and makes its contents available in your code. After importing, you access the module's contents using dot notation: `module_name.function_name`.

```python
import math
print(math.sqrt(16))           # 4.0 — must prefix with 'math.'
print(math.pi)                 # 3.14159...
```

### from

`from` is used together with `import` to import specific names directly from a module, so you can use them without the module prefix. The syntax is `from module import name1, name2`.

```python
from math import sqrt, pi
print(sqrt(16))                # 4.0 — no 'math.' prefix needed
print(pi)                      # 3.14159...
```

### as

`as` creates an alias (an alternative name) for an imported module or name. This is used to shorten long names or to avoid naming conflicts. Certain aliases are universal conventions in the Python ecosystem.

```python
import numpy as np             # 'np' is the universally accepted alias for NumPy
import torch.nn as nn          # 'nn' is the standard alias in PyTorch code
import matplotlib.pyplot as plt

# Now you write np.array() instead of numpy.array()
arr = np.array([1, 2, 3])
```

---

## A.7 Exception Handling Keywords

### try

`try` starts a block of code that might raise an exception (error). If an exception occurs inside the `try` block, Python immediately jumps to the appropriate `except` block instead of crashing. If no exception occurs, the `except` block is skipped entirely.

### except

`except` catches a specific type of exception (or all exceptions if no type is specified). You can have multiple `except` blocks to handle different error types differently. The `as` keyword can be used to capture the exception object for inspection.

### finally

`finally` defines a block that always runs, whether an exception occurred or not. It is used for cleanup actions that must happen no matter what — like closing files, releasing GPU memory, or saving a checkpoint.

### raise

`raise` deliberately triggers an exception. You use it to signal that something has gone wrong in your code. You can raise built-in exception types (like `ValueError`, `TypeError`, `RuntimeError`) or custom exceptions.

```python
def divide(a, b):
    try:
        if b == 0:
            raise ValueError("Cannot divide by zero")    # Deliberately raise
        result = a / b
    except ValueError as e:                               # Catch ValueError
        print(f"Error caught: {e}")
        result = None
    except TypeError:                                     # Catch TypeError
        print("Invalid types for division")
        result = None
    finally:                                              # Always runs
        print("Division operation complete")
    return result

print(divide(10, 3))           # 3.333... (no error)
print(divide(10, 0))           # None (ValueError caught)
```

### assert

`assert` is a debugging tool that tests whether a condition is `True`. If the condition is `False`, Python raises an `AssertionError` with an optional message. Assertions are used to catch bugs during development — they verify assumptions about the state of your data or program. In production code, assertions can be disabled globally by running Python with the `-O` (optimize) flag.

```python
batch_size = 32
assert batch_size > 0, f"Batch size must be positive, got {batch_size}"
# If batch_size were -1, this would raise:
# AssertionError: Batch size must be positive, got -1

# Common in PyTorch for shape validation:
# assert x.shape[1] == self.input_size, \
#     f"Expected input size {self.input_size}, got {x.shape[1]}"
```

---

## A.8 Context Manager Keywords

### with

`with` creates a managed context that handles setup and cleanup automatically. The object after `with` must be a **context manager** — an object that defines what happens when entering and exiting the block. The most common use is file handling (the file is automatically closed when the block ends), but in PyTorch, `with torch.no_grad():` is equally important.

```python
# File handling — file is guaranteed to close even if an error occurs
with open("example.txt", "w") as f:
    f.write("Hello, World!")
# f is automatically closed here

# The 'as' part is optional — you can use 'with' without 'as':
# with torch.no_grad():        # No 'as' needed here
#     predictions = model(data)
```

---

## A.9 Membership and Identity Keywords

### in

`in` tests whether a value exists inside a collection (list, tuple, set, dictionary, string). It returns `True` or `False`. For dictionaries, `in` checks the keys, not the values. In a `for` loop, `in` separates the loop variable from the iterable.

```python
# Membership testing
fruits = ["apple", "banana", "cherry"]
print("banana" in fruits)      # True
print("grape" in fruits)       # False

config = {"lr": 0.001, "epochs": 50}
print("lr" in config)          # True (checks keys)
print(0.001 in config)         # False (0.001 is a value, not a key)

# In a for loop
for fruit in fruits:            # 'in' separates variable from iterable
    print(fruit)

# In a string
print("torch" in "import torch")  # True
```

### is

`is` tests whether two variables point to the exact same object in memory (identity), not whether they have the same value (equality). The most important use of `is` is checking for `None`. You should always write `if x is None` rather than `if x == None`, because `is` is faster and cannot be fooled by objects that override the `==` operator.

```python
a = [1, 2, 3]
b = [1, 2, 3]
c = a

print(a == b)                  # True — same VALUE
print(a is b)                  # False — different OBJECTS in memory
print(a is c)                  # True — c points to the same object as a

# The primary use: checking for None
result = None
if result is None:             # Correct way
    print("No result yet")
```

### not

When combined with `in` or `is`, `not` inverts the test. `not in` checks that a value is absent from a collection. `is not` checks that two variables point to different objects.

```python
if "dropout" not in config:
    print("Dropout not configured, using default")

if result is not None:
    print(f"Got a result: {result}")
```

---

## A.10 Deletion and Empty Iterator Keywords

### del

`del` deletes a variable, an element from a list, or a key from a dictionary. It removes the name from the current scope. In PyTorch, you might use `del` to free GPU memory by removing references to large tensors.

```python
x = 42
del x
# print(x) would now raise NameError: name 'x' is not defined

my_list = [10, 20, 30, 40]
del my_list[1]                 # Removes the element at index 1 (value 20)
print(my_list)                 # [10, 30, 40]

config = {"lr": 0.001, "epochs": 50}
del config["epochs"]
print(config)                  # {'lr': 0.001}

# In PyTorch:
# del large_tensor              # Remove reference
# torch.cuda.empty_cache()      # Free GPU memory
```

---

# SECTION B: PROGRAMMING TERMINOLOGY AND JARGON

This section explains the conceptual terms and jargon that appear in Python tutorials, documentation, and Stack Overflow answers.

---

## B.1 Types and Variables

### Variable
A name that refers to a value stored in memory. Think of it as a label on a container. In Python, variables do not have types — values do. The same variable can refer to an integer, then a string, then a list during its lifetime. `x = 42` creates a variable named `x` pointing to the integer 42.

### Literal
A value written directly in your code. `42` is an integer literal, `"hello"` is a string literal, `[1, 2, 3]` is a list literal, `True` is a boolean literal, and `None` is the None literal. Literals are the raw values that you assign to variables.

### Expression
Any piece of code that produces a value. `2 + 3` is an expression (produces 5). `len([1, 2, 3])` is an expression (produces 3). `x > 0` is an expression (produces True or False). A single variable name like `x` is also an expression (produces whatever value x refers to).

### Statement
A complete instruction that Python can execute. `x = 5` is an assignment statement. `print("hello")` is an expression statement. `if x > 0:` starts a conditional statement. `return x` is a return statement. The distinction matters because some contexts (like lambda functions) only allow expressions, not statements.

### Dynamic Typing
Python figures out the type of a variable automatically based on the value you assign. You never write `int x = 5` — you just write `x = 5` and Python knows it is an integer. If you later write `x = "hello"`, Python is fine with that — `x` now refers to a string. This is called dynamic typing because types are determined at runtime, not at compile time.

### Static Typing
The opposite of dynamic typing. In statically typed languages like Java or C++, you declare the type of every variable at compile time (`int x = 5;`), and the compiler enforces that you only assign values of compatible types. Python's type hints (like `x: int = 5`) look similar but are not enforced at runtime — they are just documentation for humans and tools.

### Type Casting (Conversion)
Explicitly converting a value from one type to another. `int("42")` converts the string "42" to the integer 42. `float(5)` converts the integer 5 to the float 5.0. `str(42)` converts the integer 42 to the string "42". Casting is necessary when operations require specific types — for example, you cannot concatenate a string and an integer with `+`, so you must cast one of them first.

---

## B.2 Mutability and Copying

### Mutable
An object is mutable if its contents can be changed after creation. Lists, dictionaries, and sets are mutable. You can add, remove, or modify elements without creating a new object. The variable continues to point to the same object in memory; only the object's internal contents change.

```python
my_list = [1, 2, 3]
my_list.append(4)              # Modifies the existing list — it is mutable
print(my_list)                 # [1, 2, 3, 4] — same object, changed contents
```

### Immutable
An object is immutable if its contents cannot be changed after creation. Integers, floats, strings, tuples, and frozensets are immutable. Any operation that appears to "change" an immutable object actually creates a new object.

```python
name = "hello"
upper_name = name.upper()     # Does NOT modify 'name' — creates a new string
print(name)                    # "hello" — unchanged
print(upper_name)              # "HELLO" — a new string

# Tuples are immutable:
t = (1, 2, 3)
# t[0] = 99                   # This would raise TypeError!
```

Why this matters: when you pass a mutable object (like a list) to a function, the function can modify the original object. When you pass an immutable object (like an integer), the function gets a copy and cannot affect the original.

### Shallow Copy vs Deep Copy
A **shallow copy** creates a new object but fills it with references to the same nested objects. A **deep copy** creates a new object and recursively copies all nested objects, producing a fully independent clone. This distinction matters when you have nested structures (lists of lists, dicts of dicts).

```python
import copy

original = [[1, 2], [3, 4]]
shallow = original.copy()             # or list(original)
deep = copy.deepcopy(original)

original[0][0] = 999
print(shallow[0][0])                  # 999 — shallow copy shares the inner list
print(deep[0][0])                     # 1 — deep copy is fully independent
```

---

## B.3 Functions and Scope

### Parameter vs Argument
A **parameter** is the variable name in a function definition. An **argument** is the actual value you pass when calling the function. In `def add(a, b):`, `a` and `b` are parameters. In `add(3, 5)`, `3` and `5` are arguments. Many people use these words interchangeably, but the distinction can help when reading documentation.

### Positional Argument
An argument matched to a parameter by its position. In `add(3, 5)`, `3` matches the first parameter and `5` matches the second.

### Keyword Argument
An argument matched to a parameter by name. In `add(a=3, b=5)`, the names explicitly say which parameter gets which value. Keyword arguments can be in any order: `add(b=5, a=3)` is the same thing.

### Default Argument
A parameter that has a value assigned in the function definition. If the caller does not provide a value, the default is used. In `def greet(name="World"):`, the parameter `name` defaults to `"World"`. Default parameters must come after non-default ones.

### Scope
The region of code where a variable name is visible and accessible. Python has four scopes, searched in order: Local (inside the current function), Enclosing (inside any enclosing function), Global (at the module level), and Built-in (Python's pre-defined names like `len`, `print`, `range`). This is called the **LEGB rule**.

```python
x = "global"                          # Global scope

def outer():
    x = "enclosing"                   # Enclosing scope

    def inner():
        x = "local"                   # Local scope
        print(x)                      # "local" — local scope wins

    inner()

outer()
```

### Namespace
A mapping from names to objects. Each scope has its own namespace. The global namespace holds all module-level names. Each function call creates a new local namespace. `dir()` shows names in the current namespace, and `globals()` and `locals()` return the actual namespace dictionaries.

### Closure
A function that "remembers" variables from its enclosing scope even after that scope has finished executing. Closures are created when an inner function references a variable from an outer function, and the outer function returns the inner function.

```python
def make_multiplier(factor):
    def multiply(x):
        return x * factor             # 'factor' is remembered from the outer scope
    return multiply

double = make_multiplier(2)
triple = make_multiplier(3)
print(double(5))                      # 10 — factor is 2
print(triple(5))                      # 15 — factor is 3
```

### Callback
A function that is passed to another function to be called later. "Call me back when you are ready." In PyTorch, learning rate schedulers, hooks, and custom collate functions are all callbacks.

```python
def process_data(data, on_complete):
    result = [x * 2 for x in data]
    on_complete(result)                # Call the callback

def print_result(r):
    print(f"Processing complete: {r}")

process_data([1, 2, 3], on_complete=print_result)
# Output: "Processing complete: [2, 4, 6]"
```

### Decorator
A function that wraps another function to modify its behavior. The `@decorator` syntax before a function definition is shorthand for `function = decorator(function)`. Decorators add functionality without changing the original function's code.

---

## B.4 Iteration Concepts

### Iterable
Any object that can be looped over with `for`. Lists, tuples, strings, dictionaries, sets, ranges, files, and generators are all iterables. Technically, an iterable is any object that has an `__iter__` method (which returns an iterator) or a `__getitem__` method (which allows indexed access).

### Iterator
An object that produces values one at a time when you call `next()` on it. Every iterator is also an iterable, but not every iterable is an iterator. When you write `for x in my_list:`, Python calls `iter(my_list)` to get an iterator, then calls `next()` repeatedly on that iterator. When the iterator runs out of values, it raises `StopIteration`, and the loop ends.

### Generator
A special type of iterator created by a function that uses `yield`. Generators are lazy — they compute values on demand instead of storing them all in memory. A generator function looks like a normal function but uses `yield` instead of (or in addition to) `return`.

### Generator Expression
A compact syntax for creating a generator, similar to a list comprehension but with parentheses instead of brackets. `(x**2 for x in range(10))` creates a generator that produces squares on demand, while `[x**2 for x in range(10)]` creates a list with all 10 squares in memory at once.

### Comprehension
A compact syntax for creating a collection by transforming and filtering elements from an iterable. Python supports list comprehensions `[expr for x in iterable]`, dictionary comprehensions `{key: val for x in iterable}`, set comprehensions `{expr for x in iterable}`, and generator expressions `(expr for x in iterable)`.

### Enumerate
A built-in function that wraps an iterable and produces pairs of `(index, value)`. It is the standard way to get both the position and the value during iteration, and it is far cleaner than manually tracking an index counter.

### Zip
A built-in function that takes multiple iterables and produces tuples of corresponding elements. `zip([1, 2, 3], ["a", "b", "c"])` yields `(1, "a")`, `(2, "b")`, `(3, "c")`. It stops when the shortest iterable is exhausted.

---

## B.5 Object-Oriented Programming

### Object
Everything in Python is an object. An integer is an object, a string is an object, a function is an object, a class is an object. An object is a bundle of data (attributes) and behavior (methods) stored together in memory. Every object has a type (which determines what operations are valid), a value (its data), and an identity (its address in memory, checked with `id()`).

### Class
A blueprint for creating objects. A class defines what attributes and methods its instances will have. Think of a class as a cookie cutter and instances as the cookies.

### Instance
A specific object created from a class. If `Dog` is a class, then `my_dog = Dog("Rex")` creates an instance of `Dog`. Each instance has its own attribute values but shares the method definitions from the class.

### Attribute
A variable that belongs to an object. **Instance attributes** are unique to each instance (stored on `self`). **Class attributes** are shared across all instances (defined at the class level, outside of any method).

### Method
A function that belongs to a class. **Instance methods** take `self` as their first parameter and can access instance data. **Class methods** take `cls` as their first parameter and can access class-level data. **Static methods** take neither and are just regular functions namespaced under the class.

### Constructor
The `__init__` method. It runs automatically when you create a new instance and is responsible for setting up the instance's initial state (its attributes). The name comes from the idea that it "constructs" the object.

### Inheritance
The mechanism by which one class (the child or subclass) acquires all the attributes and methods of another class (the parent or superclass). The child can then add new functionality or override existing methods. Single inheritance means one parent, multiple inheritance means multiple parents.

### Polymorphism
The ability to use objects of different classes through the same interface. If both `Dog` and `Cat` have a `speak()` method, you can call `animal.speak()` without knowing whether `animal` is a Dog or a Cat. The correct method runs based on the actual type. This is what makes `model(x)` work in PyTorch — different model classes all have `forward()`, and the right one runs.

### Encapsulation
Bundling data and the methods that operate on that data together inside a class, and restricting direct access to some of the object's internals. In Python, encapsulation is a convention rather than a strict enforcement. Names starting with a single underscore (`_internal`) are "private by convention" — you can still access them, but you should not. Names starting with double underscores (`__private`) undergo name mangling, making them harder (but not impossible) to access from outside.

### Dunder Method (Magic Method)
A method whose name starts and ends with double underscores, like `__init__`, `__repr__`, `__len__`, `__add__`, `__call__`, `__iter__`, and `__getitem__`. Python calls these methods automatically in response to specific operations. `__add__` is called by the `+` operator. `__len__` is called by `len()`. `__call__` is called when you use an object as a function with parentheses. "Dunder" is short for "double underscore."

### Abstract Class
A class that cannot be instantiated directly — it exists only to be inherited from. It defines a contract: "any subclass must implement these specific methods." In Python, abstract classes are created using the `abc` module. PyTorch's `Dataset` class is effectively abstract — you must subclass it and implement `__len__` and `__getitem__`.

---

## B.6 Module and Package Terminology

### Module
A single `.py` file. When you write `import math`, you are importing the `math` module. Your own files are also modules — if you create `utils.py`, other files can `import utils`.

### Package
A directory containing multiple modules and a special `__init__.py` file. The `__init__.py` file (which can be empty) tells Python that the directory should be treated as a package. `torch` is a package, `torch.nn` is a sub-package inside it, and `torch.nn.functional` is a module inside the `nn` sub-package.

### Library
An informal term for a collection of packages and modules that provide related functionality. "NumPy" is a library, "PyTorch" is a library. There is no formal distinction between a "library" and a "package" in Python — the words are often used interchangeably, but "library" usually implies a larger, more complete collection.

### Framework
A library that provides a structure and workflow for building applications. A framework calls your code (you fill in specific pieces according to its rules), whereas a library is code that you call. PyTorch is somewhat in between — it provides structures like `nn.Module` and `DataLoader` that define how you build models and process data, but you have significant freedom in how you use them.

### Dependency
An external package that your code requires to run. If your project uses PyTorch, NumPy, and FastAPI, those are your dependencies. They are typically listed in a `requirements.txt` file (`pip install -r requirements.txt`) or a `pyproject.toml` file.

### Virtual Environment
An isolated Python installation where you can install packages without affecting your system Python or other projects. Each virtual environment has its own set of installed packages. This prevents conflicts like "Project A needs PyTorch 1.13 but Project B needs PyTorch 2.0." Created with `python -m venv myenv` or tools like `conda`.

---

## B.7 Error Terminology

### Exception
An error that occurs during program execution. When Python encounters an error (like dividing by zero), it creates an exception object and "raises" it. If no code catches the exception, the program crashes with a traceback.

### Traceback
The error report that Python prints when an unhandled exception occurs. It shows the chain of function calls that led to the error, from the most recent call at the bottom to the oldest at the top. Reading tracebacks from bottom to top is the fastest way to find the line where the error occurred and understand why.

```
Traceback (most recent call last):       # Header
  File "train.py", line 45, in main      # Oldest call
    output = model(data)
  File "model.py", line 22, in forward   # Most recent call
    x = self.layer1(x)
RuntimeError: mat1 and mat2 shapes ...   # The actual error message
```

### Built-in Exception Types
The most common exceptions you will encounter are `ValueError` (a function received a value of the right type but inappropriate value, like a negative batch size), `TypeError` (an operation received the wrong type, like adding a string to an integer), `KeyError` (a dictionary key does not exist), `IndexError` (a list index is out of range), `AttributeError` (an object does not have the attribute you tried to access), `FileNotFoundError` (a file path does not exist), `RuntimeError` (a generic runtime error, commonly used by PyTorch for GPU errors and shape mismatches), and `ImportError` (a module could not be found or imported).

---

## B.8 Common Patterns and Idioms

### Unpacking
Assigning elements of a sequence to multiple variables in one statement. Python matches variables on the left with values on the right by position. Unpacking works with any iterable (lists, tuples, function return values, etc.).

```python
# Tuple unpacking
x, y, z = (1, 2, 3)

# Star unpacking: * collects "the rest" into a list
first, *middle, last = [1, 2, 3, 4, 5]
# first=1, middle=[2, 3, 4], last=5

# Ignoring values with _
_, important_value = some_function()   # Discard the first return value

# Dictionary unpacking with **
defaults = {"lr": 0.001, "epochs": 50}
# optimizer = SGD(**defaults)  is the same as  SGD(lr=0.001, epochs=50)
```

### Truthiness and Falsiness
Every Python object has a boolean interpretation. Objects that evaluate to `False` in a boolean context are called **falsy**. The complete list of falsy values is: `False`, `None`, `0`, `0.0`, `""` (empty string), `[]` (empty list), `()` (empty tuple), `{}` (empty dict), `set()` (empty set), and any object whose class defines `__bool__` returning `False` or `__len__` returning `0`. Everything else is **truthy**.

This is why you can write `if my_list:` to check if a list has any elements, or `if not result:` to check if result is None, 0, empty, or False.

### Walrus Operator (:=)
Introduced in Python 3.8, the walrus operator assigns a value to a variable as part of an expression. It lets you compute a value, assign it to a name, and use it in the same line.

```python
# Without walrus: compute len twice or use a temporary variable
data = [1, 2, 3, 4, 5]
n = len(data)
if n > 3:
    print(f"Long list: {n} items")

# With walrus: compute and assign in one step
if (n := len(data)) > 3:
    print(f"Long list: {n} items")
```

### f-string
A string prefixed with `f` that allows you to embed Python expressions inside curly braces `{}`. The expressions are evaluated at runtime and their results are inserted into the string. f-strings support format specifications after a colon: `{value:.2f}` formats as a float with 2 decimal places, `{value:,}` adds thousands separators, and `{value:<20}` left-aligns in a 20-character field.

### Docstring
A string literal that appears as the first statement in a module, class, or function. It documents what the code does. Docstrings are accessible at runtime via the `__doc__` attribute and are used by `help()`, IDEs, and documentation generators. Triple-quoted strings (`"""..."""`) are used for docstrings because they can span multiple lines.

### Pythonic
Code that follows Python's conventions and idioms. Pythonic code is readable, concise, and uses the language's features effectively. For example, using `for item in my_list:` is Pythonic, while using `for i in range(len(my_list)):` when you do not need the index is not. Using list comprehensions instead of manual loops, `with` instead of manual open/close, and `enumerate` instead of counter variables are all Pythonic patterns.

### Hashable
An object is hashable if it has a fixed hash value that never changes during its lifetime (it has a `__hash__` method) and can be compared to other objects (it has an `__eq__` method). Hashable objects can be used as dictionary keys and set members. All immutable built-in types (int, float, str, tuple, frozenset, bool, None) are hashable. Mutable types (list, dict, set) are not hashable. This is why you cannot use a list as a dictionary key.

---

# SECTION C: ABBREVIATIONS, SHORTHAND, AND ACRONYMS — EXPANDED WITH EXAMPLES

This section covers every abbreviation, acronym, shorthand notation, naming convention, and symbol you will encounter in Python programming and machine learning code. Each entry includes a clear explanation of what the abbreviation means, where you will see it, and a concrete code example showing it in action.

---

## C.1 Programming Paradigm and Architecture Abbreviations

### OOP — Object-Oriented Programming

OOP is a programming paradigm (a style of writing code) where you organize your code into classes and objects. A class bundles data (attributes) and behavior (methods) together. PyTorch is built heavily on OOP — every model is a class, every dataset is a class, and every optimizer is a class.

```python
# OOP in action: a neural network is a class
class MyModel(nn.Module):              # A class (OOP)
    def __init__(self):                # Constructor method
        super().__init__()
        self.layer = nn.Linear(10, 5)  # An attribute (data)

    def forward(self, x):              # A method (behavior)
        return self.layer(x)

# Without OOP, you would pass raw data between loose functions.
# OOP bundles related logic together, which is why PyTorch uses it.
```

### API — Application Programming Interface

An API is the set of functions, classes, methods, and conventions that a piece of software exposes for other software to use. When someone says "the PyTorch API," they mean all the public functions and classes that PyTorch provides for you to call. When someone says "the REST API," they mean a set of web endpoints (URLs) that accept requests and return responses — which is what you build with FastAPI.

```python
# Using PyTorch's API — these are all public functions/classes PyTorch exposes
import torch
tensor = torch.zeros(3, 3)            # torch.zeros is part of PyTorch's API
model = torch.nn.Linear(10, 5)        # torch.nn.Linear is part of the API
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Another API function

# Building a REST API with FastAPI (what we will do in Section 10)
# from fastapi import FastAPI
# app = FastAPI()
#
# @app.post("/predict")               # This URL endpoint IS your API
# def predict(data: InputData):
#     result = model(data.tensor)
#     return {"prediction": result}
```

### SDK — Software Development Kit

An SDK is a collection of tools, libraries, and documentation that helps you build software for a specific platform. The PyTorch SDK includes the core library, torchvision (for computer vision), torchaudio (for audio processing), and documentation. You install the SDK with `pip install torch torchvision`.

```python
# When you install PyTorch, you are installing the SDK
# pip install torch torchvision torchaudio

# The SDK gives you everything you need:
import torch                  # Core tensor and autograd
import torchvision            # Image datasets and transforms
import torchaudio             # Audio processing
```

### CLI — Command Line Interface

A CLI is a way to interact with software by typing text commands in a terminal (as opposed to a GUI, which uses buttons and windows). Many ML tools are CLI-based. You run training scripts from the CLI, manage packages with `pip` from the CLI, and start a FastAPI server with `uvicorn` from the CLI.

```bash
# These are all CLI commands — you type them in a terminal
pip install torch                      # Install PyTorch
python train.py --epochs 100 --lr 0.001  # Run a training script with arguments
uvicorn app:app --host 0.0.0.0 --port 8000  # Start a FastAPI server
jupyter notebook                       # Launch a Jupyter notebook
```

### GUI — Graphical User Interface

A GUI is a visual interface with windows, buttons, and menus. Jupyter Notebook has a GUI (the web browser interface). TensorBoard provides a GUI for visualizing training curves. Most of your PyTorch work happens in code (CLI or notebooks), but GUIs are useful for monitoring and visualization.

### CRUD — Create, Read, Update, Delete

CRUD refers to the four basic operations for managing data. When building a REST API with FastAPI, your endpoints typically map to CRUD operations. A machine learning inference API might have endpoints to create a prediction, read model info, update the model, and delete old predictions.

```python
# CRUD operations in a FastAPI context:
# POST   /predict     -> Create a prediction (the C in CRUD)
# GET    /model/info  -> Read model metadata (the R in CRUD)
# PUT    /model       -> Update the model weights (the U in CRUD)
# DELETE /cache       -> Delete cached predictions (the D in CRUD)
```

---

## C.2 Python Tool and Environment Abbreviations

### pip — Pip Installs Packages

pip is Python's package manager — the tool you use to install external libraries. The name is a recursive acronym (the "P" stands for "Pip" itself). You use pip from the command line to install, upgrade, and remove packages.

```bash
# Installing packages
pip install torch                      # Install PyTorch
pip install torch==2.1.0               # Install a specific version
pip install -r requirements.txt        # Install all packages listed in a file
pip install --upgrade torch            # Upgrade to the latest version

# Seeing what is installed
pip list                               # Show all installed packages
pip show torch                         # Show details about a specific package

# Removing a package
pip uninstall torch
```

```python
# requirements.txt is a plain text file listing your project's dependencies:
# torch==2.1.0
# torchvision==0.16.0
# fastapi==0.104.0
# uvicorn==0.24.0
# numpy>=1.24.0
```

### venv — Virtual Environment

A venv is an isolated Python installation. It has its own copy of the Python interpreter and its own set of installed packages. This prevents conflicts between projects. If Project A needs PyTorch 1.13 and Project B needs PyTorch 2.0, each project gets its own venv with the correct version.

```bash
# Creating a virtual environment
python -m venv my_pytorch_project      # Creates a directory called my_pytorch_project/

# Activating the virtual environment
# On Linux/Mac:
source my_pytorch_project/bin/activate
# On Windows:
my_pytorch_project\Scripts\activate

# Your terminal prompt changes to show the active venv:
# (my_pytorch_project) $ pip install torch   # Installs only in THIS venv

# Deactivating when you are done
deactivate
```

### conda — Conda Package Manager

conda is an alternative to pip, commonly used in data science because it manages not just Python packages but also non-Python dependencies (like CUDA libraries for GPU support). Anaconda is a full distribution that includes conda, Python, and many pre-installed data science packages. Miniconda is a minimal version with just conda and Python.

```bash
# Creating a conda environment
conda create -n pytorch_env python=3.10
conda activate pytorch_env
conda install pytorch torchvision -c pytorch  # -c specifies the "channel" (source)
conda deactivate
```

### IDE — Integrated Development Environment

An IDE is an application for writing code that provides features like syntax highlighting (coloring different parts of code), autocompletion (suggesting function names as you type), debugging (stepping through code line by line), and integrated terminal access. The most popular IDEs for Python are VS Code (free, lightweight, highly extensible), PyCharm (feature-rich, has a free Community edition), and JupyterLab (browser-based, excellent for data exploration).

```python
# IDEs help you write code faster through features like:
# 1. Autocompletion: type "torch.nn." and the IDE shows all available classes
# 2. Error detection: the IDE underlines mistakes BEFORE you run the code
# 3. Go to definition: click on a function name to jump to its source code
# 4. Debugging: set a breakpoint and step through code line by line
# 5. Integrated terminal: run scripts without leaving the IDE
```

### REPL — Read-Eval-Print Loop

A REPL is an interactive environment where you type a line of code (Read), Python executes it (Eval), shows the result (Print), and waits for the next line (Loop). The Python interactive shell and each cell in a Jupyter notebook are REPLs. REPLs are excellent for experimentation and quick testing.

```python
# The Python REPL (what you get when you type 'python' in a terminal):
# >>> 2 + 3            <-- Read (you type this)
# 5                    <-- Eval + Print (Python computes and shows the result)
# >>> x = 10           <-- Read
# >>> x * 2            <-- Read
# 20                   <-- Print
# >>>                  <-- Loop (waiting for more input)

# Jupyter notebook cells work the same way:
# In a cell, you type code, press Shift+Enter, and see the result below.
# Each cell is one "Read-Eval-Print" cycle.
```

### PEP — Python Enhancement Proposal

A PEP is an official design document for the Python community. PEPs propose new features, describe conventions, and provide information. The most important PEPs for day-to-day coding are PEP 8 (the style guide), PEP 484 (type hints), and PEP 20 (the Zen of Python — Python's design philosophy).

```python
# PEP 8 style guide examples:

# GOOD (PEP 8 compliant):
my_variable = 42                       # snake_case for variables and functions
def calculate_loss(predictions, labels):
    return sum(predictions) / len(labels)
class MyModel:                         # PascalCase for class names
    pass
MAX_EPOCHS = 100                       # ALL_CAPS for constants

# BAD (violates PEP 8):
myVariable = 42                        # camelCase is not Pythonic
def CalculateLoss():                   # PascalCase is for classes, not functions
    pass
class my_model:                        # snake_case is for functions, not classes
    pass

# To see the Zen of Python (PEP 20), run this in Python:
import this
# It prints principles like:
# "Beautiful is better than ugly."
# "Explicit is better than implicit."
# "Simple is better than complex."
# "Readability counts."
```

---

## C.3 Dunder Method Name Abbreviations

Dunder methods (double underscore methods) have abbreviated names. Here is what each abbreviation stands for and exactly when Python calls that method.

### init — Initialization (`__init__`)

Short for "initialize." This method runs automatically when you create a new instance of a class. It sets up the object's initial state by assigning values to instance attributes. In PyTorch, `__init__` is where you define your model's layers.

```python
class Dog:
    def __init__(self, name, age):     # Runs when you create a Dog
        self.name = name               # Set up instance attributes
        self.age = age

rex = Dog("Rex", 5)                   # __init__ runs here automatically
# Python does: Dog.__init__(rex, "Rex", 5)

# In PyTorch:
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()             # Initialize the parent (nn.Module)
        self.fc1 = nn.Linear(784, 256) # Define layers in __init__
        self.fc2 = nn.Linear(256, 10)
```

### repr — Representation (`__repr__`)

Short for "represent." This method returns a string that is the "official" representation of the object. It is designed for developers — the string should ideally be unambiguous and, if possible, valid Python code that could recreate the object. Python calls `__repr__` when you type an object's name in the REPL, when you call `repr()` on it, and as a fallback when `__str__` is not defined.

```python
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"    # Looks like valid constructor call

v = Vector(3, 4)
print(repr(v))         # "Vector(3, 4)"
print(v)               # "Vector(3, 4)" — __str__ falls back to __repr__

# In the REPL:
# >>> v
# Vector(3, 4)          <-- Python calls __repr__ automatically

# PyTorch uses __repr__ extensively:
import torch
t = torch.tensor([1.0, 2.0, 3.0])
print(repr(t))         # "tensor([1., 2., 3.])"
```

### str — String (`__str__`)

Short for "string." This method returns a "human-friendly" string representation of the object. It is called by `print()` and `str()`. While `__repr__` is for developers and debugging, `__str__` is for end users and display. If a class defines `__str__`, `print()` uses it. If `__str__` is not defined, Python falls back to `__repr__`.

```python
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    def __repr__(self):
        return f"Temperature(celsius={self.celsius})"  # For developers

    def __str__(self):
        return f"{self.celsius}°C"                     # For users

t = Temperature(25)
print(str(t))          # "25°C"               — __str__ (human-friendly)
print(repr(t))         # "Temperature(celsius=25)"  — __repr__ (developer-friendly)
print(t)               # "25°C"               — print() prefers __str__
```

### len — Length (`__len__`)

Short for "length." This method is called by the built-in `len()` function. It should return an integer representing the "length" or "size" of the object. In PyTorch, custom `Dataset` classes must define `__len__` to tell the `DataLoader` how many samples exist.

```python
class Playlist:
    def __init__(self, songs):
        self.songs = songs

    def __len__(self):
        return len(self.songs)

p = Playlist(["Song A", "Song B", "Song C"])
print(len(p))          # 3 — Python calls p.__len__()

# In PyTorch:
# class MyDataset(Dataset):
#     def __len__(self):
#         return len(self.data)        # DataLoader uses this to know total samples
```

### iter — Iterator (`__iter__`)

Short for "iterate." This method is called when Python needs to loop over an object. It must return an iterator (an object with a `__next__` method). The `for` loop, `list()`, `tuple()`, `sum()`, and many other built-in functions call `__iter__` behind the scenes.

```python
class Countdown:
    def __init__(self, start):
        self.start = start

    def __iter__(self):
        self.current = self.start
        return self                    # This object is its own iterator

    def __next__(self):
        if self.current <= 0:
            raise StopIteration        # Signal "no more values"
        value = self.current
        self.current -= 1
        return value

for num in Countdown(5):               # Python calls __iter__, then __next__ repeatedly
    print(num, end=" ")                # 5 4 3 2 1
print()
```

### bool — Boolean (`__bool__`)

Short for "boolean." This method is called when Python needs to determine the "truth value" of an object — for example, in `if my_object:` or `while my_object:`. It should return `True` or `False`. If `__bool__` is not defined, Python falls back to `__len__` (an object with length 0 is falsy). If neither is defined, the object is always truthy.

```python
class TrainingBatch:
    def __init__(self, samples):
        self.samples = samples

    def __bool__(self):
        return len(self.samples) > 0   # Falsy if the batch has no samples

batch = TrainingBatch([])
if not batch:                          # Python calls batch.__bool__() -> False
    print("Empty batch, skipping")

batch2 = TrainingBatch([1, 2, 3])
if batch2:                             # True because there are samples
    print("Processing batch")
```

### getitem — Get Item (`__getitem__`)

Short for "get item." This method is called when you use square bracket indexing on an object: `obj[key]`. It enables your custom class to support the same indexing syntax as lists and dictionaries. In PyTorch, custom `Dataset` classes must define `__getitem__` to return a single data sample given an index.

```python
class MovieCollection:
    def __init__(self, movies):
        self.movies = movies

    def __getitem__(self, index):
        return self.movies[index]

collection = MovieCollection(["Inception", "Interstellar", "Tenet"])
print(collection[0])                   # "Inception" — calls __getitem__(0)
print(collection[1:3])                 # ["Interstellar", "Tenet"] — slicing works too

# In PyTorch:
# class MyDataset(Dataset):
#     def __getitem__(self, idx):
#         return self.data[idx], self.labels[idx]   # Return (sample, label)
```

### setitem — Set Item (`__setitem__`)

Short for "set item." Called when you assign a value using square bracket notation: `obj[key] = value`. It enables your custom class to support indexed assignment.

```python
class Config:
    def __init__(self):
        self._data = {}

    def __setitem__(self, key, value):
        print(f"Setting {key} = {value}")
        self._data[key] = value

    def __getitem__(self, key):
        return self._data[key]

cfg = Config()
cfg["learning_rate"] = 0.001           # Calls __setitem__("learning_rate", 0.001)
print(cfg["learning_rate"])            # Calls __getitem__("learning_rate") -> 0.001
```

### call — Callable (`__call__`)

Short for "call." This method is called when you use an object as if it were a function, with parentheses: `obj()`. This is the most important dunder method for PyTorch because it is the mechanism behind `model(input_tensor)`. When you write `model(x)`, Python calls `model.__call__(x)`, which is defined in `nn.Module` to run pre-hooks, call `self.forward(x)`, and run post-hooks.

```python
class Multiplier:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, x):
        return x * self.factor

double = Multiplier(2)
print(double(5))                       # 10 — calls double.__call__(5)
print(double(100))                     # 200

# In PyTorch, this is EXACTLY how model inference works:
# model = MyModel()
# output = model(input_tensor)         # Calls model.__call__(input_tensor)
#                                      # Which internally calls model.forward(input_tensor)
# NEVER call model.forward(x) directly — always use model(x)
```

### add, sub, mul, truediv — Arithmetic (`__add__`, `__sub__`, `__mul__`, `__truediv__`)

These are called by the `+`, `-`, `*`, and `/` operators respectively. They enable custom classes to support arithmetic. PyTorch tensors define all of these, which is why you can write `tensor_a + tensor_b`.

```python
class Money:
    def __init__(self, amount):
        self.amount = amount

    def __add__(self, other):          # Called by +
        return Money(self.amount + other.amount)

    def __sub__(self, other):          # Called by -
        return Money(self.amount - other.amount)

    def __mul__(self, factor):         # Called by *
        return Money(self.amount * factor)

    def __repr__(self):
        return f"${self.amount:.2f}"

wallet = Money(100) + Money(50)        # __add__ -> Money(150)
print(wallet)                          # "$150.00"
print(Money(100) * 3)                  # "$300.00"

# PyTorch tensors use these dunders:
import torch
a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
print(a + b)   # tensor([4., 6.])     — calls a.__add__(b)
print(a * b)   # tensor([3., 8.])     — calls a.__mul__(b)
```

### eq, lt, gt, le, ge — Comparison (`__eq__`, `__lt__`, `__gt__`, `__le__`, `__ge__`)

These stand for "equal," "less than," "greater than," "less than or equal," and "greater than or equal." They are called by the `==`, `<`, `>`, `<=`, and `>=` operators respectively.

```python
class Version:
    def __init__(self, major, minor):
        self.major = major
        self.minor = minor

    def __eq__(self, other):           # Called by ==
        return self.major == other.major and self.minor == other.minor

    def __lt__(self, other):           # Called by <
        if self.major != other.major:
            return self.major < other.major
        return self.minor < other.minor

    def __repr__(self):
        return f"v{self.major}.{self.minor}"

v1 = Version(2, 1)
v2 = Version(2, 3)
print(v1 == v2)                        # False — __eq__
print(v1 < v2)                         # True  — __lt__ (2.1 < 2.3)
```

### enter, exit — Context Manager (`__enter__`, `__exit__`)

These make an object usable with the `with` statement. `__enter__` runs when entering the `with` block (setup), and `__exit__` runs when leaving it (cleanup). `__exit__` receives exception information and runs even if an error occurred.

```python
class GPUMemoryTracker:
    def __enter__(self):
        self.start_memory = 0          # Simulated
        print("Tracking GPU memory...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_memory = 100               # Simulated
        print(f"GPU memory used: {end_memory - self.start_memory} MB")
        return False                   # Do not suppress exceptions

with GPUMemoryTracker() as tracker:
    print("  Training the model...")
# Output:
# Tracking GPU memory...
#   Training the model...
# GPU memory used: 100 MB

# PyTorch's torch.no_grad() is a context manager:
# with torch.no_grad():      # __enter__ disables gradient tracking
#     output = model(data)
#                              # __exit__ re-enables gradient tracking
```

### contains — Containment (`__contains__`)

Called by the `in` operator. Returns `True` if the object "contains" the given item.

```python
class NumberRange:
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __contains__(self, number):
        return self.start <= number <= self.end

valid_epochs = NumberRange(1, 100)
print(50 in valid_epochs)              # True  — __contains__(50)
print(200 in valid_epochs)             # False — __contains__(200)
```

---

## C.4 Variable Naming Convention Abbreviations

These are shortened words that Python developers universally use in variable names. They are not Python syntax — they are community conventions that make code more compact and readable once you know them.

### idx — Index

Used when a variable represents a position or index number in a sequence.

```python
for idx, item in enumerate(["cat", "dog", "bird"]):
    print(f"Index {idx}: {item}")

# In PyTorch DataLoader:
# for batch_idx, (data, labels) in enumerate(train_loader):
#     print(f"Processing batch {batch_idx}")
```

### fn or func — Function

Used when a variable holds a reference to a function.

```python
import torch.nn as nn

loss_fn = nn.CrossEntropyLoss()        # The "function" that computes loss
activation_fn = nn.ReLU()              # The "function" that applies activation
transform_func = lambda x: x / 255.0  # A data transformation "function"

# Using the function stored in the variable:
loss = loss_fn(predictions, labels)
```

### num — Number (count of something)

Used as a prefix to indicate "the count of" something.

```python
num_classes = 10                       # Number of output categories
num_epochs = 100                       # Number of training iterations
num_workers = 4                        # Number of parallel data loading processes
num_layers = 6                         # Number of layers in the model
num_samples = len(dataset)             # Number of data points
```

### cfg or config — Configuration

Used for variables or files that hold settings and hyperparameters.

```python
# As a dictionary
model_config = {
    "hidden_size": 256,
    "num_layers": 4,
    "dropout": 0.3,
}

# As a file (config.yaml or config.json)
# Often loaded at the start of a training script:
import json
with open("config.json") as f:
    cfg = json.load(f)
print(cfg["hidden_size"])              # 256
```

### params — Parameters

Used for collections of model parameters (weights and biases) or function parameters.

```python
import torch.nn as nn

model = nn.Linear(10, 5)

# model.parameters() returns all trainable parameters (weights and biases)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")    # 55 (10*5 weights + 5 biases)

# Also used for optimizer hyperparameters:
optim_params = {"lr": 0.001, "weight_decay": 1e-4}
```

### lr — Learning Rate

The most frequently abbreviated hyperparameter in all of machine learning. The learning rate controls how big each weight update step is during training. A smaller LR means smaller, more cautious steps; a larger LR means bigger, faster steps (but risk overshooting).

```python
lr = 0.001                             # A common default learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# Learning rate schedulers adjust lr during training:
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
# This multiplies lr by 0.1 every 30 epochs: 0.001 -> 0.0001 -> 0.00001
```

### bs — Batch Size

The number of samples processed together in one forward/backward pass. Larger batch sizes use more GPU memory but provide more stable gradient estimates.

```python
bs = 32                                # Process 32 samples at a time
train_loader = DataLoader(dataset, batch_size=bs, shuffle=True)
```

### dim — Dimension

Used in two contexts: the number of dimensions a tensor has (a 2D tensor has 2 dims), or a specific axis along which an operation is performed.

```python
import torch

t = torch.tensor([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0]])

print(t.dim())                         # 2 — this tensor has 2 dimensions
print(t.sum(dim=0))                    # [5., 7., 9.] — sum along dimension 0 (rows)
print(t.sum(dim=1))                    # [6., 15.] — sum along dimension 1 (columns)
```

### grad — Gradient

The derivative of the loss function with respect to a parameter. Gradients tell the optimizer which direction and how much to adjust each weight.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)   # Tell PyTorch to track operations on x
y = x ** 2                                    # y = 9.0
y.backward()                                  # Compute gradient: dy/dx = 2*x = 6
print(x.grad)                                 # tensor(6.) — the gradient of y with respect to x
```

### pred or preds — Prediction(s)

The output of a model — what the model "predicts" for a given input.

```python
# model produces raw scores (logits)
logits = model(input_data)                     # Raw predictions

# Convert to class predictions
preds = logits.argmax(dim=1)                   # Index of highest score = predicted class
print(f"Predictions: {preds}")                 # e.g., tensor([3, 7, 1, 0])
```

### val — Validation

Short for "validation" — the process of evaluating your model on data it was not trained on, to check if it generalizes. "val_loss" means the loss computed on the validation set, "val_acc" means validation accuracy.

```python
# Typical training loop variables
train_loss = 0.0
val_loss = 0.0                                 # "validation loss"
val_acc = 0.0                                  # "validation accuracy"

# Data splits
train_loader = DataLoader(train_dataset, batch_size=32)
val_loader = DataLoader(val_dataset, batch_size=32)   # Validation data loader
```

### acc — Accuracy

The fraction of predictions that are correct. Ranges from 0.0 (all wrong) to 1.0 (all correct), often displayed as a percentage.

```python
correct = 92
total = 100
acc = correct / total
print(f"Accuracy: {acc:.2%}")                  # "Accuracy: 92.00%"
```

### opt or optim — Optimizer

The algorithm that updates model weights based on gradients. Common optimizers include SGD (Stochastic Gradient Descent), Adam, and AdamW.

```python
import torch.optim as optim

opt = optim.Adam(model.parameters(), lr=0.001)

# The training step:
opt.zero_grad()                                # Clear old gradients
loss.backward()                                # Compute new gradients
opt.step()                                     # Update weights using the optimizer
```

### ckpt — Checkpoint

A saved snapshot of the model's state (and optionally the optimizer state, epoch number, and loss) at a specific point during training. Checkpoints let you resume training after an interruption or load the best model for inference.

```python
# Saving a checkpoint
ckpt = {
    "epoch": 50,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": 0.342,
}
torch.save(ckpt, "model_checkpoint.pth")

# Loading a checkpoint
ckpt = torch.load("model_checkpoint.pth")
model.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
start_epoch = ckpt["epoch"]
```

### src and dst — Source and Destination

Used when copying, moving, or transforming data from one location to another.

```python
import shutil
from pathlib import Path

src = Path("/data/raw/images")                 # Source: where the data is now
dst = Path("/data/processed/images")           # Destination: where it should go

# shutil.copy(src / "image001.jpg", dst / "image001.jpg")

# Also appears in PyTorch for device transfers:
# src_device = "cpu"
# dst_device = "cuda"
# tensor = tensor.to(dst_device)
```

### tmp or temp — Temporary

A variable or file that is used briefly and then discarded. Temporary files are often created during data preprocessing and deleted afterward.

```python
import tempfile

# Create a temporary directory for intermediate results
tmp_dir = tempfile.mkdtemp()
print(f"Temporary directory: {tmp_dir}")

# Temporary variables in computations
tmp = x * 2                                    # Intermediate result
result = tmp + bias                            # Final result
# 'tmp' is no longer needed after this
```

### ctx — Context

Short for "context," used to hold state that needs to be passed between methods. In PyTorch's autograd, `ctx` is used in custom `Function` classes to save information from the forward pass that is needed in the backward pass.

```python
# In PyTorch custom autograd functions:
# class MyReLU(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, input):
#         ctx.save_for_backward(input)           # Save context for backward pass
#         return input.clamp(min=0)
#
#     @staticmethod
#     def backward(ctx, grad_output):
#         input, = ctx.saved_tensors             # Retrieve saved context
#         grad_input = grad_output.clone()
#         grad_input[input < 0] = 0
#         return grad_input
```

### cls — Class (in class methods)

The conventional name for the first parameter of a `@classmethod`. Just as `self` refers to the instance, `cls` refers to the class itself. It is used in alternative constructors and factory methods.

```python
class Model:
    def __init__(self, name, version):
        self.name = name
        self.version = version

    @classmethod
    def from_pretrained(cls, model_name):       # cls = the Model class itself
        print(f"Loading pretrained {model_name}")
        return cls(name=model_name, version="pretrained")  # cls() creates an instance

model = Model.from_pretrained("ResNet50")
# This is the same pattern used by Hugging Face:
# model = AutoModel.from_pretrained("bert-base-uncased")
```

### var — Variable or Variance

Depending on context, "var" can mean a general variable or specifically the statistical variance (the measure of how spread out numbers are).

```python
import torch

data = torch.tensor([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
mean = data.mean()                             # Average
var = data.var()                               # Variance (spread of values)
std = data.std()                               # Standard deviation (square root of variance)
print(f"Mean: {mean:.2f}, Var: {var:.2f}, Std: {std:.2f}")
```

### img — Image

```python
from PIL import Image
import torchvision.transforms as transforms

img = Image.open("photo.jpg")                  # Load an image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
img_tensor = transform(img)                    # Convert to tensor [3, 224, 224]
```

### feat or features — Features

The input variables or characteristics of your data. For a house price prediction model, features might include square footage, number of bedrooms, and zip code. For an image, features are the pixel values (or learned representations from convolutional layers).

```python
num_features = 10                              # Each data sample has 10 input features
model = nn.Linear(num_features, 1)             # Map 10 features to 1 output

# In CNNs, "feature maps" are the outputs of convolutional layers:
# conv_layer = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3)
# The 64 output channels are 64 "feature maps"
```

---

## C.5 File Extension Abbreviations

### .py — Python Source File

A plain text file containing Python code. This is the standard extension for all Python scripts and modules.

```bash
# Running a Python file:
python train.py
python -m my_package.module            # Run a module inside a package
```

### .pth — PyTorch File

The conventional extension for saved PyTorch models and checkpoints. It stands for "PyTorch." The file contains serialized Python objects (tensors, dictionaries) saved with `torch.save()`.

```python
# Saving
torch.save(model.state_dict(), "model_weights.pth")
torch.save(full_checkpoint, "checkpoint_epoch50.pth")

# Loading
state_dict = torch.load("model_weights.pth")
model.load_state_dict(state_dict)
```

### .pt — PyTorch Tensor File

Another common extension for PyTorch saved files. Some projects use `.pt` for individual tensors and `.pth` for full model checkpoints, but the distinction is purely conventional — both use the same `torch.save` format.

```python
# Saving a tensor
torch.save(my_tensor, "embeddings.pt")
# Loading it back
loaded_tensor = torch.load("embeddings.pt")
```

### .ipynb — Interactive Python Notebook

The file format for Jupyter notebooks. The name stands for "Interactive Python Notebook" (the "nb" is for "notebook"). These are JSON files that contain a mix of code cells, output cells, and markdown text cells.

```bash
# Opening a notebook:
jupyter notebook my_analysis.ipynb
# Or uploading to Google Colab at colab.research.google.com
```

### .json — JavaScript Object Notation

A text-based data format for storing structured data. Despite the "JavaScript" in the name, JSON is used universally in Python for configuration files, API responses, and data exchange.

```python
import json

# Reading JSON
with open("config.json") as f:
    config = json.load(f)                      # Parse JSON into a Python dict

# Writing JSON
with open("results.json", "w") as f:
    json.dump({"accuracy": 0.95, "loss": 0.12}, f, indent=2)
```

### .csv — Comma-Separated Values

A plain text format where each line is a data record and fields are separated by commas. The simplest and most universal tabular data format.

```python
import csv

# Reading a CSV
with open("data.csv") as f:
    reader = csv.reader(f)
    for row in reader:
        print(row)                             # Each row is a list of strings

# In practice, you usually use pandas:
# import pandas as pd
# df = pd.read_csv("data.csv")
```

### .yaml or .yml — YAML Ain't Markup Language

A human-friendly data serialization format often used for configuration files. YAML is more readable than JSON for complex, nested configurations.

```yaml
# config.yaml
model:
  name: ResNet50
  num_classes: 10
training:
  batch_size: 32
  learning_rate: 0.001
  epochs: 100
```

```python
# Reading YAML in Python (requires: pip install pyyaml)
import yaml
with open("config.yaml") as f:
    config = yaml.safe_load(f)
print(config["training"]["learning_rate"])      # 0.001
```

---

## C.6 Standard Library and Built-in Function Abbreviations

### dir — Directory (of names)

The `dir()` function returns a list of all names (attributes and methods) that an object has. It stands for "directory" in the sense of "a listing" — like a phone directory lists names. This is extremely useful for exploring unfamiliar objects in the REPL.

```python
import torch

# See everything available on a tensor
t = torch.tensor([1.0, 2.0, 3.0])
all_names = dir(t)
print(len(all_names))                          # Over 500 attributes and methods!

# Filter to just the useful ones (exclude dunder methods)
public_methods = [name for name in dir(t) if not name.startswith("_")]
print(public_methods[:10])                     # ['abs', 'abs_', 'absolute', ...]

# dir() with no arguments shows names in the current scope
x = 42
y = "hello"
print(dir())                                   # [..., 'x', 'y'] among built-in names
```

### abs — Absolute Value

Returns the non-negative value of a number (removes the sign).

```python
print(abs(-7))                                 # 7
print(abs(7))                                  # 7
print(abs(-3.14))                              # 3.14

import torch
t = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(torch.abs(t))                            # tensor([2., 1., 0., 1., 2.])
```

### max and min — Maximum and Minimum

Return the largest or smallest value from an iterable or from two or more arguments.

```python
print(max(3, 7, 2, 9, 1))                     # 9
print(min(3, 7, 2, 9, 1))                     # 1
print(max([10, 20, 30]))                       # 30

# With a key function (useful for finding the best model):
models = [("A", 0.85), ("B", 0.92), ("C", 0.78)]
best = max(models, key=lambda m: m[1])         # Find model with highest accuracy
print(f"Best model: {best}")                   # ('B', 0.92)
```

### str, int, float, list, dict, tuple, set — Type Constructor Functions

These are both type names and constructor functions. They convert values to the specified type or create empty instances.

```python
str(42)                                        # "42" — integer to string
int("42")                                      # 42 — string to integer
float("3.14")                                  # 3.14 — string to float
list((1, 2, 3))                                # [1, 2, 3] — tuple to list
tuple([1, 2, 3])                               # (1, 2, 3) — list to tuple
dict([("a", 1), ("b", 2)])                     # {'a': 1, 'b': 2} — pairs to dict
set([1, 2, 2, 3, 3])                           # {1, 2, 3} — list to set (removes duplicates)
```

### isinstance — Is Instance Of

Checks whether an object is an instance of a specific class (or a tuple of classes). Returns `True` or `False`. This is the Pythonic way to check an object's type, preferred over `type(x) == SomeClass`.

```python
x = 42
print(isinstance(x, int))                     # True
print(isinstance(x, (int, float)))            # True — is it int OR float?
print(isinstance(x, str))                     # False

# In PyTorch, isinstance is used to handle different input types:
# if isinstance(input, torch.Tensor):
#     process_tensor(input)
# elif isinstance(input, np.ndarray):
#     input = torch.from_numpy(input)
```

### enumerate — Add Index Numbers to an Iterable

Wraps an iterable and produces `(index, value)` pairs. The name means "to count off items one by one."

```python
fruits = ["apple", "banana", "cherry"]
for i, fruit in enumerate(fruits):
    print(f"{i}: {fruit}")
# 0: apple
# 1: banana
# 2: cherry

# Start counting from a different number:
for i, fruit in enumerate(fruits, start=1):
    print(f"{i}: {fruit}")
# 1: apple
# 2: banana
# 3: cherry
```

### zip — Combine Iterables in Parallel

Takes multiple iterables and produces tuples of corresponding elements, like a zipper interleaving the teeth of two sides. Stops at the shortest iterable.

```python
names = ["Alice", "Bob", "Charlie"]
scores = [95, 87, 92]
grades = ["A", "B+", "A-"]

for name, score, grade in zip(names, scores, grades):
    print(f"{name}: {score} ({grade})")
# Alice: 95 (A)
# Bob: 87 (B+)
# Charlie: 92 (A-)

# Creating a dictionary from two lists:
score_dict = dict(zip(names, scores))
print(score_dict)                              # {'Alice': 95, 'Bob': 87, 'Charlie': 92}
```

### map — Apply Function to Every Element

Takes a function and an iterable, and applies the function to each element, producing a lazy iterator of results.

```python
numbers = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, numbers))
print(squared)                                 # [1, 4, 9, 16, 25]

# Converting a list of strings to integers:
str_numbers = ["10", "20", "30"]
int_numbers = list(map(int, str_numbers))
print(int_numbers)                             # [10, 20, 30]
```

### filter — Keep Elements That Match a Condition

Takes a function that returns True/False and an iterable, keeping only elements where the function returns True.

```python
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
evens = list(filter(lambda x: x % 2 == 0, numbers))
print(evens)                                   # [2, 4, 6, 8, 10]

# Filter out NaN values (common in data cleaning):
import math
values = [1.0, float('nan'), 3.0, float('nan'), 5.0]
clean = list(filter(lambda x: not math.isnan(x), values))
print(clean)                                   # [1.0, 3.0, 5.0]
```

### sorted — Return a New Sorted List

Creates a new sorted list from any iterable. Does not modify the original. The `key` parameter specifies a function that extracts a comparison value from each element.

```python
numbers = [3, 1, 4, 1, 5, 9, 2, 6]
print(sorted(numbers))                         # [1, 1, 2, 3, 4, 5, 6, 9]
print(sorted(numbers, reverse=True))           # [9, 6, 5, 4, 3, 2, 1, 1]

# Sort models by accuracy (descending)
results = [
    {"name": "ModelA", "accuracy": 0.85},
    {"name": "ModelB", "accuracy": 0.92},
    {"name": "ModelC", "accuracy": 0.78},
]
ranked = sorted(results, key=lambda r: r["accuracy"], reverse=True)
for r in ranked:
    print(f"  {r['name']}: {r['accuracy']:.2%}")
# ModelB: 92.00%
# ModelA: 85.00%
# ModelC: 78.00%
```

### any and all — Aggregate Boolean Checks

`any()` returns `True` if at least one element is truthy. `all()` returns `True` only if every element is truthy. These are useful for quick checks across collections.

```python
losses = [0.5, 0.3, 0.001, 0.8]

# Has ANY loss dropped below 0.01?
print(any(loss < 0.01 for loss in losses))     # True (0.001 < 0.01)

# Have ALL losses dropped below 1.0?
print(all(loss < 1.0 for loss in losses))      # True

# Checking if all required files exist:
from pathlib import Path
required_files = ["train.csv", "val.csv", "test.csv"]
# all_exist = all(Path(f).exists() for f in required_files)
```

---

## C.7 Operator and Symbol Shorthand

### := Walrus Operator (Assignment Expression)

Assigns a value to a variable as part of an expression. Named "walrus" because `:=` looks like a walrus on its side (the colon is the eyes, the equals sign is the tusks).

```python
# Without walrus: call len() twice or use a temp variable
data = [1, 2, 3, 4, 5]
if len(data) > 3:
    print(f"Long list: {len(data)} items")     # len() called twice

# With walrus: compute once, assign, and test in the same line
if (n := len(data)) > 3:
    print(f"Long list: {n} items")             # n is available here
```

### // Floor Division

Divides and rounds down to the nearest integer (toward negative infinity).

```python
print(7 // 2)                                  # 3 (not 3.5)
print(7 / 2)                                   # 3.5 (regular division)
print(-7 // 2)                                 # -4 (rounds toward negative infinity)

# Useful for calculating number of batches:
num_samples = 100
batch_size = 32
num_batches = num_samples // batch_size        # 3 full batches
remainder = num_samples % batch_size           # 4 leftover samples
```

### % Modulo (Remainder)

Returns the remainder after division.

```python
print(10 % 3)                                  # 1 (10 divided by 3 is 3 remainder 1)
print(15 % 5)                                  # 0 (evenly divisible)

# Common uses:
# Check if a number is even or odd
if epoch % 2 == 0:
    print("Even epoch")

# Do something every N iterations (e.g., print every 100 batches)
for batch_idx in range(500):
    if batch_idx % 100 == 0:
        print(f"Progress: batch {batch_idx}")
```

### ** Exponentiation

Raises a number to a power.

```python
print(2 ** 10)                                 # 1024
print(3 ** 0.5)                                # 1.732... (square root of 3)

# In machine learning, used for exponential decay:
initial_lr = 0.1
decay_factor = 0.95
lr_at_epoch_50 = initial_lr * (decay_factor ** 50)
print(f"LR at epoch 50: {lr_at_epoch_50:.6f}") # 0.007694
```

### @ Matrix Multiplication Operator

Performs matrix multiplication on two arrays or tensors. Introduced in Python 3.5 specifically for scientific computing and machine learning.

```python
import torch

A = torch.tensor([[1.0, 2.0],
                   [3.0, 4.0]])
B = torch.tensor([[5.0, 6.0],
                   [7.0, 8.0]])

print(A @ B)                                   # Matrix multiplication
# tensor([[19., 22.],
#          [43., 50.]])

# CRITICAL DISTINCTION:
print(A * B)                                   # Element-wise multiplication (WRONG for matmul!)
# tensor([[ 5., 12.],
#          [21., 32.]])

# A neural network layer is essentially: output = input @ weights.T + bias
```

### * and ** in Function Context — Unpacking Operators

A single `*` unpacks a list or tuple into positional arguments. A double `**` unpacks a dictionary into keyword arguments.

```python
# * unpacking
def add(a, b, c):
    return a + b + c

numbers = [1, 2, 3]
print(add(*numbers))                           # Same as add(1, 2, 3) -> 6

# ** unpacking
def create_model(name, hidden_size, dropout):
    print(f"Creating {name}: hidden={hidden_size}, dropout={dropout}")

config = {"name": "ResNet", "hidden_size": 256, "dropout": 0.3}
create_model(**config)                         # Same as create_model(name="ResNet", ...)
```

### -> Return Type Annotation Arrow

Used in function signatures to indicate the return type. It is purely informational (Python does not enforce it) but helps with documentation and IDE support.

```python
def compute_loss(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """The -> float tells you this function returns a float."""
    loss = ((predictions - targets) ** 2).mean()
    return loss.item()                         # .item() converts tensor to Python float
```

### _ Underscore (Multiple Meanings)

The underscore character has several distinct meanings in Python depending on context.

```python
# 1. Throwaway variable — "I don't care about this value"
_, max_index = torch.max(tensor, dim=1)        # Discard the max values, keep indices

for _ in range(5):                              # Loop 5 times, don't need the counter
    print("Training...")

# 2. Last result in the REPL
# >>> 2 + 3
# 5
# >>> _ + 10
# 15                                           # _ holds the previous result (5)

# 3. Numeric separator (makes large numbers readable)
big_number = 1_000_000                         # Same as 1000000, but easier to read
learning_rate = 1e-4                           # Scientific notation: 0.0001

# 4. Private by convention (single leading underscore)
class Model:
    def __init__(self):
        self._internal_state = {}              # "Don't access this from outside"
        self.public_attribute = 42             # "This is part of the public interface"

# 5. Name mangling (double leading underscore)
class Model:
    def __init__(self):
        self.__secret = 42                     # Becomes _Model__secret internally
        # This makes it harder (but not impossible) to access from outside.
```

---

## C.8 Common PyTorch-Specific Abbreviations

These abbreviations appear constantly in PyTorch code and documentation.

### nn — Neural Network (`torch.nn`)

The module containing all neural network building blocks: layers, loss functions, containers, and the `Module` base class.

```python
import torch.nn as nn

layer = nn.Linear(784, 256)                    # A fully connected layer
activation = nn.ReLU()                          # An activation function
loss_function = nn.CrossEntropyLoss()           # A loss function
container = nn.Sequential(layer, activation)    # A sequence of layers
```

### F — Functional (`torch.nn.functional`)

The module containing functional (stateless) versions of operations. While `nn.ReLU()` creates an object you can reuse, `F.relu(x)` is a plain function call. Both do the same computation, but the `nn` version stores itself as a layer in the model, while the `F` version is called directly.

```python
import torch.nn.functional as F

# Functional versions — stateless, called directly
output = F.relu(input_tensor)                  # Apply ReLU activation
output = F.softmax(logits, dim=1)              # Convert logits to probabilities
loss = F.cross_entropy(predictions, labels)    # Compute loss
output = F.dropout(x, p=0.5, training=True)   # Apply dropout
```

### optim — Optimizer (`torch.optim`)

The module containing all optimization algorithms (the algorithms that update model weights during training).

```python
import torch.optim as optim

optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = optim.Adam(model.parameters(), lr=0.001)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
```

### cuda — Compute Unified Device Architecture

NVIDIA's parallel computing platform. In PyTorch, "cuda" refers to NVIDIA GPUs. When you write `.to("cuda")` or `.cuda()`, you are moving data to the GPU.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tensor = torch.randn(3, 3).to(device)         # Move tensor to GPU
model = model.to(device)                        # Move model to GPU

print(torch.cuda.is_available())               # True if a GPU is detected
print(torch.cuda.get_device_name(0))           # e.g., "NVIDIA Tesla T4"
print(torch.cuda.memory_allocated())           # Bytes of GPU memory in use
```

### cpu — Central Processing Unit

The main processor in your computer. In PyTorch, "cpu" is the default device where tensors are created. Moving data from GPU back to CPU is required before converting to NumPy or printing.

```python
gpu_tensor = torch.randn(3, 3, device="cuda")
cpu_tensor = gpu_tensor.cpu()                  # Move back to CPU
numpy_array = cpu_tensor.numpy()               # Now you can convert to NumPy
```

### mps — Metal Performance Shaders

Apple's GPU computing framework for Apple Silicon (M1, M2, M3, M4 chips). In PyTorch, "mps" is the device name for Apple GPUs, just as "cuda" is for NVIDIA GPUs.

```python
if torch.backends.mps.is_available():
    device = torch.device("mps")               # Use Apple GPU
    tensor = torch.randn(3, 3).to(device)
```

---

## C.9 Machine Learning and Data Science Abbreviations

These abbreviations appear in machine learning literature, tutorials, and code.

### ML — Machine Learning

The broad field of algorithms that learn patterns from data. Deep learning is a subset of ML.

### DL — Deep Learning

Machine learning using neural networks with multiple layers (hence "deep"). PyTorch is a DL framework.

### AI — Artificial Intelligence

The broadest term, encompassing any system that exhibits intelligent behavior. ML is a subset of AI. DL is a subset of ML.

### NLP — Natural Language Processing

The field of ML that deals with text and language. Examples include translation, text classification, question answering, and chatbots. PyTorch is widely used for NLP through libraries like Hugging Face Transformers.

### CV — Computer Vision

The field of ML that deals with images and video. Examples include image classification, object detection, and image generation. PyTorch is the dominant framework for CV research.

### CNN — Convolutional Neural Network

A type of neural network designed for processing grid-structured data like images. CNNs use convolutional layers that apply small filters across the input to detect patterns like edges, textures, and shapes.

```python
import torch.nn as nn

cnn = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1),    # Convolutional layer
    nn.ReLU(),
    nn.MaxPool2d(2),                                # Pooling layer
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
)
```

### RNN — Recurrent Neural Network

A type of neural network designed for sequential data (text, time series). RNNs process inputs one step at a time, maintaining a hidden state that carries information from previous steps.

### LSTM — Long Short-Term Memory

An improved version of RNN that can learn long-range dependencies. LSTMs use a gating mechanism to control what information is remembered and what is forgotten.

```python
lstm = nn.LSTM(input_size=128, hidden_size=256, num_layers=2, batch_first=True)
```

### GAN — Generative Adversarial Network

A pair of neural networks (a generator and a discriminator) that compete against each other to generate realistic data (images, audio, etc.).

### GPU — Graphics Processing Unit

A processor with thousands of cores optimized for parallel computation. Originally designed for rendering graphics, now essential for deep learning due to the massive parallelism of matrix operations.

### TPU — Tensor Processing Unit

Google's custom chip designed specifically for machine learning. TPUs are available in Google Colab and Google Cloud.

### FLOPS — Floating Point Operations Per Second

A measure of computational performance. Used to compare the speed of different hardware (GPUs, TPUs) and the computational cost of different models.

### EDA — Exploratory Data Analysis

The process of examining a dataset to understand its structure, patterns, and anomalies before building a model. Typically involves computing statistics, creating visualizations, and checking for missing values.

### ETL — Extract, Transform, Load

A data pipeline pattern: extract data from a source, transform it (clean, normalize, augment), and load it into the destination (a model, a database, or a file). PyTorch's `DataLoader` with custom `Dataset` and `transforms` is essentially an ETL pipeline.

### SOTA — State of the Art

The best-performing model or technique on a specific benchmark at a given time. "This model achieves SOTA on ImageNet" means it has the highest accuracy ever recorded on that dataset.

### HP — Hyperparameters

Settings that control the training process but are not learned from data. Examples include learning rate, batch size, number of layers, and dropout rate. "HP tuning" or "HPO" (hyperparameter optimization) is the process of finding the best hyperparameters.

---

## C.10 Web and Deployment Abbreviations

These appear when deploying models with FastAPI (Section 10 of the PyTorch guide).

### REST — Representational State Transfer

An architectural style for designing web APIs. RESTful APIs use HTTP methods (GET, POST, PUT, DELETE) to perform operations on resources identified by URLs. FastAPI is designed for building REST APIs.

```python
# A REST API endpoint in FastAPI:
# POST /predict              — Create a prediction (send data, get result)
# GET /model/info            — Read model metadata
# GET /health                — Check if the server is running
```

### HTTP — Hypertext Transfer Protocol

The protocol used for communication on the web. When you make an API call, you send an HTTP request and receive an HTTP response. Common HTTP methods are GET (retrieve data), POST (send data), PUT (update data), and DELETE (remove data).

### JSON — JavaScript Object Notation (in API context)

The standard format for data exchange in REST APIs. When you send data to a FastAPI endpoint or receive a prediction, it is typically in JSON format.

```python
# Sending a prediction request (client side):
import requests
response = requests.post(
    "http://localhost:8000/predict",
    json={"features": [1.0, 2.0, 3.0, 4.0]}  # JSON body
)
prediction = response.json()                    # Parse JSON response
print(prediction)                               # {"class": 3, "confidence": 0.95}
```

### URL — Uniform Resource Locator

A web address. In FastAPI, each endpoint has a URL path like `/predict` or `/model/info`.

### ASGI — Asynchronous Server Gateway Interface

The protocol that FastAPI uses to communicate with the web server. Uvicorn is an ASGI server that runs FastAPI applications.

```bash
# Start a FastAPI app using the Uvicorn ASGI server:
uvicorn main:app --host 0.0.0.0 --port 8000
# main = the Python file (main.py)
# app = the FastAPI instance variable name
# --host 0.0.0.0 = accept connections from any IP
# --port 8000 = listen on port 8000
```

### CORS — Cross-Origin Resource Sharing

A security mechanism that controls which websites can call your API. When building a FastAPI backend that a web frontend calls, you need to configure CORS to allow requests from the frontend's domain.

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],                       # Allow all origins (use specific domains in production)
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### ENV — Environment Variables

Configuration values stored in the operating system's environment rather than in code. Used for secrets (API keys, database passwords) and deployment settings. Often stored in a `.env` file.

```python
import os

# Reading environment variables
model_path = os.getenv("MODEL_PATH", "default_model.pth")  # With fallback
api_key = os.environ["API_KEY"]                             # Raises KeyError if missing

# .env file contents:
# MODEL_PATH=/models/production/resnet50.pth
# API_KEY=sk-abc123
# DEBUG=true
```

---

## C.11 Mathematical Notation Abbreviations

These appear in loss functions, optimizers, and academic papers.

### SGD — Stochastic Gradient Descent

The most fundamental optimization algorithm. "Stochastic" means it uses a random subset (mini-batch) of data per step rather than the entire dataset. Every other optimizer is a variation or improvement on SGD.

### Adam — Adaptive Moment Estimation

The most popular optimizer in deep learning. It adapts the learning rate individually for each parameter based on estimates of the first moment (mean) and second moment (variance) of the gradients. Adam combines the benefits of SGD with momentum and RMSprop.

```python
# SGD: simple, requires careful LR tuning
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam: adaptive, works well out of the box for most problems
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

### BCE — Binary Cross-Entropy

A loss function for binary classification (two classes: yes/no, cat/dog). Measures how far the predicted probabilities are from the true labels (0 or 1).

### CE — Cross-Entropy

A loss function for multi-class classification (more than two classes). The generalization of BCE to multiple classes.

### MSE — Mean Squared Error

A loss function for regression (predicting continuous values). It computes the average of the squared differences between predictions and true values.

```python
# Choosing a loss function based on the task:
bce_loss = nn.BCEWithLogitsLoss()              # Binary classification
ce_loss = nn.CrossEntropyLoss()                # Multi-class classification
mse_loss = nn.MSELoss()                        # Regression
```

### ReLU — Rectified Linear Unit

The most popular activation function: `ReLU(x) = max(0, x)`. It outputs the input directly if positive, or zero if negative. Its simplicity and effectiveness made it the default choice in most neural networks.

### NaN — Not a Number

A special floating-point value representing an undefined or unrepresentable result (like 0/0). NaN values poison computations — any operation involving NaN produces NaN. In training, NaN losses usually indicate a learning rate that is too high or numerical instability.

```python
import math
print(float('nan'))                            # nan
print(math.isnan(float('nan')))                # True

# In PyTorch, check for NaN in your loss:
# if torch.isnan(loss):
#     print("NaN loss detected! Stopping training.")
#     break
```

### Inf — Infinity

A special floating-point value representing infinity. Can be positive (`float('inf')`) or negative (`float('-inf')`). Like NaN, infinity can indicate numerical problems in training.

```python
print(float('inf'))                            # inf
print(float('-inf'))                           # -inf
print(float('inf') > 1e308)                   # True — infinity is larger than any number
```

---

*This completes the expanded abbreviations reference. Combined with Sections A and B, this document explains every piece of jargon, every keyword, every abbreviation, and every symbol you will encounter in Python programming and machine learning code. Keep it as a companion reference throughout the PyTorch learning path.*
