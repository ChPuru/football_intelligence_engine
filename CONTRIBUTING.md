# Contributing to Football Intelligence Engine

Thank you for your interest in contributing!

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/football_intelligence_engine.git`
3. Create a virtual environment: `python -m venv venv`
4. Install dependencies: `pip install -r requirements.txt`

## Development

### Project Structure
- `src/` - Core modules (vision, analytics, tactical, prediction, insights, utils)
- `dashboard/` - Streamlit interactive app
- `notebooks/` - Demo scripts
- `config/` - YAML configuration files

### Code Style
- Clean code without comments (production-ready)
- Type hints on all functions
- Follow PEP 8 guidelines

### Running Tests
```bash
# Run demo to verify functionality
python notebooks/demo_advanced_features.py

# Launch dashboard
streamlit run dashboard/app.py
```

## Submitting Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Test thoroughly
4. Submit a Pull Request

## Areas for Contribution

- [ ] Real-time video processing
- [ ] Additional formation templates
- [ ] More prediction models
- [ ] Enhanced visualizations
- [ ] Documentation improvements
- [ ] Unit tests
