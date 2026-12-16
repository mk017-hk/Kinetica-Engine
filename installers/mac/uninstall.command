#!/bin/bash
# Removes what "Install Kinetica" added: ~/Kinetica (source, models,
# environment) and ~/Applications/Kinetica.app. Your videos and the
# NAME_kinetica result folders next to them are not touched. Apple's Command
# Line Tools stay (other programs use them).
KHOME="${KINETICA_HOME:-$HOME/Kinetica}"
APP="$HOME/Applications/Kinetica.app"
echo "This deletes:"
echo "   $KHOME   ($(du -sh "$KHOME" 2>/dev/null | cut -f1))"
echo "   $APP"
echo "Your videos and result folders are kept."
read -r -p "Type yes to delete: " answer
if [ "$answer" = "yes" ]; then
    rm -rf "$KHOME" "$APP"
    echo "Kinetica is removed."
else
    echo "Nothing deleted."
fi
