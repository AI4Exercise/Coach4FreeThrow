# Contributing to Coach4FreeThrow

Thank you for your interest in contributing to Coach4FreeThrow! This document provides guidelines for contributing to the project.

## How to Contribute

### Reporting Issues

- Use the GitHub issue tracker to report bugs
- Describe the issue clearly with steps to reproduce
- Include system information (OS, Python version, GPU if applicable)
- Attach relevant logs or error messages

### Suggesting Features

- Open an issue with the "enhancement" label
- Clearly describe the feature and its use case
- Discuss the feature with maintainers before implementation

### Code Contributions

1. **Fork the Repository**
   - Fork the project on GitHub
   - Clone your fork locally

2. **Create a Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**
   - Follow the existing code style
   - Add tests for new features
   - Update documentation as needed

4. **Test Your Changes**
   ```bash
   python setup/test_installation.py
   # Run your specific tests
   ```

5. **Commit Your Changes**
   - Use clear, descriptive commit messages
   - Reference issue numbers if applicable

6. **Push and Create Pull Request**
   - Push your branch to your fork
   - Create a pull request with a clear description
   - Link any related issues

## Code Style Guidelines

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Add docstrings to functions and classes
- Keep lines under 100 characters when possible

## Testing

- Add unit tests for new functionality
- Ensure all existing tests pass
- Test with both local and API-based models when applicable

## Documentation

- Update README.md for user-facing changes
- Add docstrings for new functions/classes
- Update requirements.txt if adding dependencies

## Model Support

When adding support for new vision models:
1. Follow the existing pattern in `free_throw_coach.py`
2. Add initialization method (`_init_<model>_model`)
3. Add calling method (`_call_<model>_vision`)
4. Update model mappings and documentation
5. Test thoroughly with sample videos

## Questions?

Feel free to open an issue for any questions about contributing!
