#!/bin/bash

echo "Setting up SUMO for traffic simulation..."
echo "==========================================="

# Check if SUMO is installed
if ! command -v sumo &> /dev/null; then
    echo "SUMO not found. Installing SUMO..."
    
    # Add SUMO repository
    sudo add-apt-repository ppa:sumo/stable -y
    sudo apt-get update
    
    # Install SUMO
    sudo apt-get install -y sumo sumo-tools sumo-doc
    
    echo "SUMO installed successfully!"
else
    echo "SUMO is already installed."
fi

# Find SUMO installation path
SUMO_PATH=$(which sumo)
if [ -n "$SUMO_PATH" ]; then
    # Get the parent directory of sumo binary
    SUMO_BIN_DIR=$(dirname "$SUMO_PATH")
    # SUMO_HOME is typically the parent of bin directory
    export SUMO_HOME=$(dirname "$SUMO_BIN_DIR")"/share/sumo"
    
    echo "SUMO found at: $SUMO_PATH"
    echo "Setting SUMO_HOME to: $SUMO_HOME"
    
    # Add to bashrc for permanent setup
    echo "" >> ~/.bashrc
    echo "# SUMO Configuration" >> ~/.bashrc
    echo "export SUMO_HOME=\"$SUMO_HOME\"" >> ~/.bashrc
    echo "export LIBSUMO_AS_TRACI=1" >> ~/.bashrc
    
    # Also export for current session
    export LIBSUMO_AS_TRACI=1
    
    echo "Environment variables added to ~/.bashrc"
    echo ""
    echo "Configuration complete!"
    echo ""
    echo "To apply the changes, either:"
    echo "1. Run: source ~/.bashrc"
    echo "2. Or open a new terminal"
    echo ""
    echo "Then you can run the traffic control scripts:"
    echo "  python simple_traffic_control.py"
    echo "  python simple_demo.py"
else
    echo "Error: Could not find SUMO installation"
    exit 1
fi