#include "Platform.h"

#ifdef _WIN32
#	ifndef NOMINMAX
#		define NOMINMAX
#	endif
#	include <windows.h>
#else
#	include <dlfcn.h>
#endif

namespace ipk
{

std::string PluginDirectory()
{
#ifdef _WIN32
	HMODULE hm = nullptr;
	if( !GetModuleHandleExW( GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                         reinterpret_cast< LPCWSTR >( &PluginDirectory ), &hm ) )
		return std::string();
	std::wstring buf( 32768, L'\0' );
	DWORD n = GetModuleFileNameW( hm, &buf[ 0 ], 32768 );
	if( n == 0 || n >= 32768 )
		return std::string();
	std::wstring path( buf.c_str(), n );
	size_t slash = path.find_last_of( L"\\/" );
	if( slash != std::wstring::npos )
		path.resize( slash );
	int len = WideCharToMultiByte( CP_UTF8, 0, path.c_str(), (int)path.size(), nullptr, 0, nullptr, nullptr );
	std::string out( len, '\0' );
	if( len > 0 )
		WideCharToMultiByte( CP_UTF8, 0, path.c_str(), (int)path.size(), &out[ 0 ], len, nullptr, nullptr );
	return out;
#else
	Dl_info info;
	if( !dladdr( reinterpret_cast< void* >( &PluginDirectory ), &info ) || !info.dli_fname )
		return std::string();
	std::string path( info.dli_fname );
	size_t slash = path.find_last_of( '/' );
	return slash == std::string::npos ? std::string( "." ) : path.substr( 0, slash );
#endif
}

} // namespace ipk
