import platform

result = sum(i * i for i in range(1_000_000))

print(f"Python version: {platform.python_version()}")
print(f"Sum of squares: {result}")

assert result == 333332833333500000
print("Calculation completed successfully.")