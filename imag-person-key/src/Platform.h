#pragma once
#include <string>

namespace ipk
{
// Folder that contains this plugin's DLL (UTF-8). Empty string if it can't be found.
// Lives in its own file so <windows.h> is included without the FFGL SDK's trimming defines.
std::string PluginDirectory();
} // namespace ipk
