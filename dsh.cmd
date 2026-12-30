@echo off
"C:\Users\ASUS\.local\node\node.exe" --import "file:///E:/deepseek-harness/node_modules/tsx/dist/esm/index.mjs" "E:\deepseek-harness\apps\cli\src\bin.ts" %*
exit /b %errorlevel%
