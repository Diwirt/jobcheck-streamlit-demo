"""Fictional postings for demonstrating the detector."""

EMPTY_POSTING = {
    "title": "",
    "description": "",
    "company_profile": "",
    "requirements": "",
    "benefits": "",
    "required_experience": "",
    "telecommuting": False,
    "has_company_logo": False,
    "has_questions": False,
}

SUSPICIOUS_POSTING = {
    "title": "Work-from-home data entry clerk",
    "description": (
        "Immediate openings! Make $5,000 every week working just a few hours from home. "
        "No interview or experience is required. To claim your spot, pay a refundable "
        "equipment fee and send your bank details before your first day."
    ),
    "requirements": "Must be able to start immediately and pay the equipment fee.",
    "telecommuting": True,
}

TYPICAL_POSTING = {
    "title": "Library services assistant",
    "description": (
        "Help visitors check out materials, use the library catalogue and register for events. "
        "You will shelve returns, prepare reading room displays and cover the front desk on "
        "alternate Saturdays. The role is 30 hours a week at the main branch."
    ),
    "company_profile": (
        "The Northfield Public Library serves residents through three branches and a mobile library. "
        "Our staff run community programmes, maintain the collection and help visitors access information."
    ),
    "requirements": "Customer service experience and basic computer skills. Training is provided on the catalogue system.",
    "benefits": "Paid time off, a transit subsidy and a training allowance.",
    "required_experience": "Entry level",
    "has_company_logo": True,
    "has_questions": True,
}
